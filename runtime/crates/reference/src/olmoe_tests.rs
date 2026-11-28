// =============================================================================
// File: olmoe_tests.rs
// Description: ADR-0066 section 9 tests 1, 2 and 4 on the CPU oracle: the router on an injected row,
//              row invariance, and the hostile suite (ties, NaN and infinite logits, all-equal
//              logits, an expert no row chose, `top_k` above the expert count, an infinite router row).
// Example: cargo test -p tenta-reference --lib olmoe
// =============================================================================

use super::*;

/// A deterministic stream of `f32` values in `[-scale, scale)`, each a multiple of `scale · 2⁻²³`
/// (xorshift64*, the top 24 bits): the generator the injected-row fixture is written in, so a
/// backend's test can rebuild the same row and router without a file.
struct Stream(u64);

impl Stream {
    fn next(&mut self, scale: f32) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let word = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let signed = (word >> 40) as i32 - (1 << 23);
        signed as f32 * (scale / (1 << 23) as f32)
    }

    fn take(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.next(scale)).collect()
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// A small model with the oracle's whole structure: 2 layers, 4 heads of 16, 8 experts of width 32,
/// top 3, every weight drawn from [`Stream`].
fn synthetic(seed: u64, workers: usize) -> OlmoeModel {
    let shape = OlmoeShape {
        layers: 2,
        hidden: 64,
        heads: 4,
        head_dim: 16,
        expert_width: 32,
        router: RouterSpec::olmoe(8, 3),
        rope_base: 10_000.0,
        epsilon: 1e-5,
        vocabulary: 40,
        context: 64,
    };
    shape.admit().expect("the synthetic shape is admitted");
    let mut stream = Stream(seed);
    let (hidden, width, experts) = (shape.hidden, shape.expert_width, shape.router.expert_count);
    let mut matrix = |rows: usize, columns: usize, scale: f32| Matrix {
        rows,
        columns,
        storage: Storage::Values(stream.take(rows * columns, scale)),
    };
    let embedding = matrix(shape.vocabulary, hidden, 1.0);
    let head = matrix(shape.vocabulary, hidden, 0.25);
    let layers = (0..shape.layers)
        .map(|_| Layer {
            attn_norm: matrix(1, hidden, 1.0).into_values(),
            query: matrix(hidden, hidden, 0.25),
            key: matrix(hidden, hidden, 0.25),
            value: matrix(hidden, hidden, 0.25),
            output: matrix(hidden, hidden, 0.25),
            q_norm: matrix(1, hidden, 1.0).into_values(),
            k_norm: matrix(1, hidden, 1.0).into_values(),
            ffn_norm: matrix(1, hidden, 1.0).into_values(),
            router: matrix(experts, hidden, 0.5).into_values(),
            gate: matrix(width * experts, hidden, 0.25),
            up: matrix(width * experts, hidden, 0.25),
            down: matrix(hidden * experts, width, 0.25),
        })
        .collect();
    OlmoeModel {
        shape,
        decoder: None,
        embedding,
        head,
        output_norm: matrix(1, hidden, 1.0).into_values(),
        layers,
        workers,
    }
}

fn olmoe_router() -> RouterSpec {
    RouterSpec::olmoe(8, 3)
}

// ----- the product -------------------------------------------------------------------------------

/// **The product is ADR-0066's 16 interleaved partials and halving tree**, not a running sum: with
/// `2²⁴` at term 0, `−2²⁴` at term 8 and ones at terms 1 and 2, a running sum loses both ones
/// against `2²⁴` and answers 0; the partials cancel `2²⁴` in the tree's first level and answer 2.
#[test]
fn the_product_is_sixteen_partials_and_the_halving_tree() {
    let mut weight = [0.0_f32; 32];
    weight[0] = 16_777_216.0;
    weight[8] = -16_777_216.0;
    weight[1] = 1.0;
    weight[2] = 1.0;
    let input = [1.0_f32; 32];
    let running = weight.iter().fold(0.0_f32, |sum, value| sum + value);
    assert_eq!(running, 0.0);
    assert_eq!(dot(&weight, &input), 2.0);
    // partial 0 holds terms 0 and 16: 2^24 + 1 rounds to 2^24 there (ties to even), and the tree
    // then cancels it against term 8, so the term at 16 is gone and the answer stays 2
    weight[16] = 1.0;
    assert_eq!(dot(&weight, &input), 2.0);
}

// ----- test 1: the router on an injected row -----------------------------------------------------

/// **Test 1, by the definition**: a one-hot router makes the logits the injected row's own values
/// exactly, so the selection and the weights can be written out from ADR-0066 §1 by hand: `m` the
/// largest chosen logit, `e = f32(tenta_exp(f64(f32(l − m))))`, the normaliser over all eight
/// experts in ascending index from `+0.0`, `p = f32(e / Z)`.
#[test]
fn an_injected_row_routes_to_the_definition() {
    let spec = olmoe_router();
    let hidden = [0.5_f32, -1.25, 2.0, 0.75, 2.0, -3.0, 1.5, 0.0];
    let mut router = vec![0.0_f32; 64];
    for expert in 0..8 {
        router[expert * 8 + expert] = 1.0;
    }
    let logits = router_logits(&spec, &router, &hidden);
    assert_eq!(bits(&logits), bits(&hidden));
    let route = route(&spec, &logits).expect("an admitted router routes");
    // 2.0 at experts 2 and 4 (a tie, both chosen), then 1.5 at expert 6
    assert_eq!(route.experts, vec![2, 4, 6]);
    let peak = 2.0_f32;
    let e = |logit: f32| tenta_exp(f64::from(logit - peak)) as f32;
    let mut normaliser = 0.0_f32;
    for logit in hidden {
        normaliser += e(logit);
    }
    let expected: Vec<f32> = [2.0_f32, 2.0, 1.5]
        .iter()
        .map(|logit| e(*logit) / normaliser)
        .collect();
    assert_eq!(bits(&route.weights), bits(&expected));
    // OLMoE does not renormalise: the chosen weights sum below one
    assert!(route.weights.iter().sum::<f32>() < 0.99);
}

/// The injected-row fixture at OLMoE's own router shape (64 experts, top 8, a 2,048-wide row):
/// the row is `Stream(0x0123_4567_89AB_CDEF).take(2048, 1.0)`, the router the next `64 · 2048`
/// values at scale `1/16`. **This is a regression pin recorded from this oracle**, the values a
/// backend's route kernel must reproduce bit for bit (ADR-0066 §9 test 1); the definition itself
/// is checked by hand in [`an_injected_row_routes_to_the_definition`].
#[test]
fn the_olmoe_shaped_injected_row_routes_to_its_pinned_bits() {
    let spec = RouterSpec::olmoe(64, 8);
    let mut stream = Stream(0x0123_4567_89AB_CDEF);
    let hidden = stream.take(2048, 1.0);
    let router = stream.take(64 * 2048, 1.0 / 16.0);
    let logits = router_logits(&spec, &router, &hidden);
    let route = route(&spec, &logits).expect("an admitted router routes");
    assert_eq!(route.experts, PINNED_EXPERTS.to_vec());
    assert_eq!(bits(&route.weights), PINNED_WEIGHTS.to_vec());
    assert_eq!(
        logits
            .iter()
            .map(|value| value.to_bits())
            .fold(0_u64, |hash, word| {
                hash.rotate_left(5) ^ u64::from(word)
            }),
        PINNED_LOGITS_DIGEST
    );
}

/// The fixture's chosen experts, its weights' bits (0.040492672, 0.042665374, 0.04083978,
/// 0.03458808, 0.038454536, 0.05928149, 0.06490291, 0.037447903) and a digest of its 64 logits'
/// bits (`rotate_left(5) ^ bits`, in expert order).
const PINNED_EXPERTS: [usize; 8] = [2, 9, 22, 37, 38, 43, 57, 61];
const PINNED_WEIGHTS: [u32; 8] = [
    0x3d25_dba5,
    0x3d2e_c1e3,
    0x3d27_479d,
    0x3d0d_ac3b,
    0x3d1d_8281,
    0x3d72_d126,
    0x3d84_ebd1,
    0x3d19_62f9,
];
const PINNED_LOGITS_DIGEST: u64 = 0x4456_ab68_e17c_24ca;

// ----- the renormalisation and the other router records ------------------------------------------

/// **`normalise_topk` changes the normaliser, not the order**: the chosen `e` summed in ascending
/// index. It gives the chosen-only softmax's bits exactly (the same `m`, the same `e`, the same
/// sum); OLMoE's record does not renormalise. `routed_scale` is one multiplication after it.
#[test]
fn the_renormalisation_divides_by_the_chosen_sum() {
    let logits = [0.25_f32, -0.5, 1.75, 1.0, -2.0, 0.5, 1.25, 0.0];
    let olmoe = route(&olmoe_router(), &logits).expect("routes");
    let renormalised = RouterSpec {
        normalise_topk: true,
        ..olmoe_router()
    };
    let chosen_only = RouterSpec {
        softmax_scope: SoftmaxScope::ChosenOnly,
        ..olmoe_router()
    };
    let topk = route(&renormalised, &logits).expect("routes");
    assert_eq!(topk.experts, vec![2, 3, 6]);
    assert_eq!(olmoe.experts, topk.experts);
    let e: Vec<f32> = [1.75_f32, 1.0, 1.25]
        .iter()
        .map(|logit| tenta_exp(f64::from(logit - 1.75)) as f32)
        .collect();
    let sum = e[0] + e[1] + e[2];
    let expected: Vec<f32> = e.iter().map(|value| value / sum).collect();
    assert_eq!(bits(&topk.weights), bits(&expected));
    assert_eq!(
        bits(&route(&chosen_only, &logits).expect("routes").weights),
        bits(&expected)
    );
    assert!((topk.weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(olmoe.weights.iter().sum::<f32>() < topk.weights.iter().sum::<f32>());
    let scaled = route(
        &RouterSpec {
            routed_scale: 2.5,
            ..renormalised
        },
        &logits,
    )
    .expect("routes");
    let expected: Vec<f32> = expected.iter().map(|value| value * 2.5).collect();
    assert_eq!(bits(&scaled.weights), bits(&expected));
}

/// The sigmoid record: `f32(1 / (1 + tenta_exp(−l)))` in binary64, divided by the ascending sum of
/// the chosen ones only when `normalise_topk`.
#[test]
fn a_sigmoid_router_follows_its_record() {
    let logits = [0.25_f32, -0.5, 1.75, 1.0, -2.0, 0.5, 1.25, 0.0];
    let sigmoid = RouterSpec {
        scoring: RouterScoring::Sigmoid,
        ..olmoe_router()
    };
    let plain = route(&sigmoid, &logits).expect("routes");
    let s: Vec<f32> = [1.75_f32, 1.0, 1.25]
        .iter()
        .map(|logit| (1.0 / (1.0 + tenta_exp(-f64::from(*logit)))) as f32)
        .collect();
    assert_eq!(plain.experts, vec![2, 3, 6]);
    assert_eq!(bits(&plain.weights), bits(&s));
    let normalised = route(
        &RouterSpec {
            normalise_topk: true,
            ..sigmoid
        },
        &logits,
    )
    .expect("routes");
    let sum = s[0] + s[1] + s[2];
    let expected: Vec<f32> = s.iter().map(|value| value / sum).collect();
    assert_eq!(bits(&normalised.weights), bits(&expected));
}

// ----- test 4: the hostile suite ------------------------------------------------------------------

/// **`top_k` outside `1..=expert_count` is refused**, as are a chosen-only softmax that also
/// renormalises, a scope on a sigmoid router and a non-finite scale; a logit row of another length
/// is refused at the route. A shape carrying such a router is refused as a whole.
#[test]
fn an_impossible_router_record_is_refused() {
    for (top_k, experts) in [(9, 8), (0, 8), (1, 0), (65, 64)] {
        assert!(matches!(
            RouterSpec::olmoe(experts, top_k).admit(),
            Err(OlmoeError::TopKOutOfRange { .. })
        ));
    }
    assert!(matches!(
        route(&RouterSpec::olmoe(8, 9), &[0.0; 8]),
        Err(OlmoeError::TopKOutOfRange { .. })
    ));
    for refused in [
        RouterSpec {
            softmax_scope: SoftmaxScope::ChosenOnly,
            normalise_topk: true,
            ..olmoe_router()
        },
        RouterSpec {
            scoring: RouterScoring::Sigmoid,
            softmax_scope: SoftmaxScope::ChosenOnly,
            ..olmoe_router()
        },
        RouterSpec {
            routed_scale: f32::INFINITY,
            ..olmoe_router()
        },
    ] {
        assert!(matches!(refused.admit(), Err(OlmoeError::RouterRecord(_))));
    }
    assert!(matches!(
        route(&olmoe_router(), &[0.0; 7]),
        Err(OlmoeError::LogitCount { .. })
    ));
    let mut shape = *synthetic(1, 1).shape();
    shape.router.top_k = 9;
    assert!(shape.admit().is_err());
}

/// **Ties go to the lower index; `−0.0` equals `+0.0`; all-equal logits choose the first `k` with
/// equal weights** (`e = 1`, `Z = 8`, `p = 1/8` exactly).
#[test]
fn ties_and_equal_logits_choose_the_lower_index() {
    let tied = [1.0_f32, 3.0, 3.0, 2.0, 3.0, 0.0, 3.0, -1.0];
    assert_eq!(
        route(&olmoe_router(), &tied).expect("routes").experts,
        vec![1, 2, 4]
    );
    let zeros = [0.0_f32, -0.0, 0.0, -0.0, 0.0, 0.0, -0.0, 0.0];
    let negative_first = [-0.0_f32, 0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    for row in [zeros, negative_first] {
        let routed = route(&olmoe_router(), &row).expect("routes");
        assert_eq!(routed.experts, vec![0, 1, 2]);
        assert_eq!(bits(&routed.weights), bits(&[0.125; 3]));
    }
    let equal = [7.5_f32; 8];
    let routed = route(&olmoe_router(), &equal).expect("routes");
    assert_eq!(routed.experts, vec![0, 1, 2]);
    assert_eq!(bits(&routed.weights), bits(&[0.125; 3]));
}

/// **NaN orders below every number and is chosen only when fewer than `k` numbers exist, by
/// ascending index; one NaN logit makes the normaliser and so every weight of the row NaN**;
/// `±∞` are numbers; `m = +∞` makes `∞ − ∞` NaN. `−∞` logits have `e = 0` and stay finite.
#[test]
fn non_finite_logits_follow_ieee_arithmetic() {
    let nan = f32::NAN;
    let spec = olmoe_router();
    // two numbers, so the third choice is the lowest-index NaN
    let few = [nan, 1.0, nan, 2.0, nan, nan, nan, nan];
    let routed = route(&spec, &few).expect("routes");
    assert_eq!(routed.experts, vec![0, 1, 3]);
    assert!(routed.weights.iter().all(|weight| weight.is_nan()));
    // a NaN not chosen still poisons the normaliser over all experts
    let one = [0.5_f32, 1.0, nan, 2.0, 3.0, -1.0, 0.0, 0.25];
    let routed = route(&spec, &one).expect("routes");
    assert_eq!(routed.experts, vec![1, 3, 4]);
    assert!(routed.weights.iter().all(|weight| weight.is_nan()));
    // every logit NaN: the first k by index, every weight NaN
    let routed = route(&spec, &[nan; 8]).expect("routes");
    assert_eq!(routed.experts, vec![0, 1, 2]);
    assert!(routed.weights.iter().all(|weight| weight.is_nan()));
    // +inf is the largest number: m = +inf, inf - inf = NaN
    let infinite = [1.0_f32, f32::INFINITY, 2.0, 0.0, -1.0, 0.5, 0.25, 3.0];
    let routed = route(&spec, &infinite).expect("routes");
    assert_eq!(routed.experts, vec![1, 2, 7]);
    assert!(routed.weights.iter().all(|weight| weight.is_nan()));
    // -inf logits are numbers below every finite one, chosen only when they must be, e = 0
    let low = [
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        5.0,
        f32::NEG_INFINITY,
        4.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    let routed = route(&spec, &low).expect("routes");
    assert_eq!(routed.experts, vec![0, 2, 4]);
    let e4 = tenta_exp(-1.0) as f32;
    let normaliser = 1.0_f32 + e4;
    assert_eq!(
        bits(&routed.weights),
        bits(&[0.0, 1.0 / normaliser, e4 / normaliser])
    );
}

/// **A router weight row of infinities**: a row's logit there is `+∞` (an all-positive row), `−∞`
/// (an all-negative row) or NaN (`∞ − ∞` inside the partials, mixed signs), by IEEE arithmetic. The
/// selection stays deterministic; a `+∞` or NaN logit makes the row's weights and output NaN, a `−∞`
/// one is never chosen and has `e = 0`. A poisoned row never moves another row's bits.
#[test]
fn an_infinite_router_row_poisons_only_its_own_rows() {
    let mut model = synthetic(7, 3);
    let hidden = model.shape.hidden;
    let spec = model.shape.router;
    model.layers[0].router[5 * hidden..6 * hidden].fill(f32::INFINITY);
    let mut stream = Stream(99);
    let positive: Vec<f32> = stream
        .take(hidden, 1.0)
        .iter()
        .map(|v| v.abs() + 0.125)
        .collect();
    let negative: Vec<f32> = positive.iter().map(|value| -value).collect();
    let mixed = stream.take(hidden, 1.0);
    let router = &model.layers[0].router;
    let logits = router_logits(&spec, router, &positive);
    assert_eq!(logits[5], f32::INFINITY);
    let routed = route(&spec, &logits).expect("routes");
    assert!(routed.experts.contains(&5));
    assert!(routed.weights.iter().all(|weight| weight.is_nan()));
    let logits = router_logits(&spec, router, &negative);
    assert_eq!(logits[5], f32::NEG_INFINITY);
    let routed = route(&spec, &logits).expect("routes");
    assert!(!routed.experts.contains(&5));
    assert!(routed.weights.iter().all(|weight| weight.is_finite()));
    assert!(router_logits(&spec, router, &mixed)[5].is_nan());

    let layer = &model.layers[0];
    let pass: Vec<f32> = [positive.as_slice(), &negative, &mixed].concat();
    let together = model.routed(layer, &pass, 3).expect("routes");
    for (row, input) in [&positive, &negative, &mixed].iter().enumerate() {
        let alone = model.routed(layer, input, 1).expect("routes");
        let output = &together[row * hidden..(row + 1) * hidden];
        if row == 1 {
            assert!(output.iter().all(|value| value.is_finite()));
            assert_eq!(bits(output), bits(&alone));
        } else {
            assert!(output.iter().all(|value| value.is_nan()), "row {row}");
            assert!(alone.iter().all(|value| value.is_nan()), "row {row}");
        }
    }
}

/// **An expert no row chose is a defined case**: a pass in which some experts get no row answers
/// every row as it answers alone.
#[test]
fn an_expert_with_no_rows_costs_nothing_and_changes_nothing() {
    let model = synthetic(11, 2);
    let hidden = model.shape.hidden;
    let normed = Stream(5).take(2 * hidden, 1.0);
    let layer = &model.layers[0];
    let spec = &model.shape.router;
    let mut used = [false; 8];
    for row in normed.chunks_exact(hidden) {
        for expert in route(spec, &router_logits(spec, &layer.router, row))
            .expect("routes")
            .experts
        {
            used[expert] = true;
        }
    }
    assert!(
        used.iter().any(|used| !used),
        "two rows of top 3 leave an expert idle"
    );
    let together = model.routed(layer, &normed, 2).expect("routes");
    for row in 0..2 {
        let alone = model
            .routed(layer, &normed[row * hidden..(row + 1) * hidden], 1)
            .expect("routes");
        assert_eq!(
            bits(&together[row * hidden..(row + 1) * hidden]),
            bits(&alone)
        );
    }
}

// ----- test 2: row invariance --------------------------------------------------------------------

/// **The combine sums in ascending expert index whatever order the terms come in**: every order of
/// three terms gives the same bits; two terms of one expert are refused.
#[test]
fn a_rows_result_does_not_depend_on_the_order_its_experts_ran() {
    let mut stream = Stream(3);
    let outputs: Vec<Vec<f32>> = (0..3).map(|_| stream.take(16, 1000.0)).collect();
    let weights = [0.3_f32, 0.1, 0.6];
    let experts = [5_usize, 1, 9];
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let results: Vec<Vec<u32>> = orders
        .iter()
        .map(|order| {
            let terms: Vec<(usize, f32, &[f32])> = order
                .iter()
                .map(|&index| (experts[index], weights[index], outputs[index].as_slice()))
                .collect();
            bits(&combine(16, &terms).expect("combines"))
        })
        .collect();
    assert!(results.windows(2).all(|pair| pair[0] == pair[1]));
    // the ascending order, written out: expert 1, then 5, then 9, from +0.0
    let expected: Vec<f32> = (0..16)
        .map(|c| {
            let mut sum = 0.0_f32;
            for index in [1, 0, 2] {
                sum += weights[index] * outputs[index][c];
            }
            sum
        })
        .collect();
    assert_eq!(results[0], bits(&expected));
    assert!(matches!(
        combine(16, &[(4, 1.0, &outputs[0]), (4, 1.0, &outputs[1])]),
        Err(OlmoeError::DuplicateExpert(4))
    ));
}

/// **Test 2 on the routed block**: a row through the routed feed-forward alone, in a pass of seven,
/// and at another position of a reversed pass gives the same bits.
#[test]
fn a_row_routes_alone_as_in_any_pass() {
    let model = synthetic(21, 3);
    let hidden = model.shape.hidden;
    let rows = 7;
    let normed = Stream(8).take(rows * hidden, 1.0);
    for layer in &model.layers {
        let together = model.routed(layer, &normed, rows).expect("routes");
        let reversed: Vec<f32> = normed
            .chunks_exact(hidden)
            .rev()
            .flatten()
            .copied()
            .collect();
        let backwards = model.routed(layer, &reversed, rows).expect("routes");
        for row in 0..rows {
            let alone = model
                .routed(layer, &normed[row * hidden..(row + 1) * hidden], 1)
                .expect("routes");
            let mirrored = rows - 1 - row;
            assert_eq!(
                bits(&together[row * hidden..(row + 1) * hidden]),
                bits(&alone)
            );
            assert_eq!(
                bits(&backwards[mirrored * hidden..(mirrored + 1) * hidden]),
                bits(&alone)
            );
        }
    }
}

/// **Test 2 on the whole model**: a prompt fed at once with every row answered (the prefill and
/// verify shape), fed one token a call (decode), and fed in uneven chunks gives every position's
/// logits the same bits.
#[test]
fn prefill_decode_and_verify_rows_answer_the_same_bits() {
    let model = synthetic(31, 3);
    let tokens = [3_u32, 17, 0, 39, 22, 8, 8];
    let mut whole = model.session();
    let every: Vec<usize> = (0..tokens.len()).collect();
    let at_once: Vec<Vec<u32>> = whole
        .feed_rows(&model, &tokens, &every)
        .expect("feeds")
        .iter()
        .map(|row| bits(row))
        .collect();
    assert_eq!(at_once.len(), tokens.len());
    let mut stepped = model.session();
    for (index, token) in tokens.iter().enumerate() {
        let row = stepped.feed(&model, &[*token]).expect("feeds");
        assert_eq!(bits(&row), at_once[index], "decode position {index}");
    }
    let mut chunked = model.session();
    let mut index = 0;
    for chunk in [2_usize, 3, 2] {
        let rows: Vec<usize> = (0..chunk).collect();
        for row in chunked
            .feed_rows(&model, &tokens[index..index + chunk], &rows)
            .expect("feeds")
        {
            assert_eq!(bits(&row), at_once[index], "chunked position {index}");
            index += 1;
        }
    }
    assert_eq!(chunked.position(), tokens.len());
}

/// **The worker count moves no bit**: one thread and five answer the same logits.
#[test]
fn the_worker_count_moves_no_bit() {
    let tokens = [1_u32, 2, 3, 4, 5];
    let answers: Vec<Vec<u32>> = [1, 5]
        .iter()
        .map(|&workers| {
            let model = synthetic(41, workers);
            bits(&model.session().feed(&model, &tokens).expect("feeds"))
        })
        .collect();
    assert_eq!(answers[0], answers[1]);
}

/// A token outside the vocabulary and an empty or overlong call are refused before any work.
#[test]
fn a_call_outside_the_model_is_refused() {
    let model = synthetic(51, 1);
    let mut session = model.session();
    assert!(matches!(
        session.feed(&model, &[40]),
        Err(OlmoeError::TokenOutsideVocabulary(40))
    ));
    assert!(matches!(
        session.feed(&model, &[]),
        Err(OlmoeError::InvalidInputLength(0))
    ));
    assert!(matches!(
        session.feed(&model, &[1; 65]),
        Err(OlmoeError::InvalidInputLength(65))
    ));
    assert_eq!(session.position(), 0);
}
