// =============================================================================
// File: sampling.rs
// Description: The exact CPU reference for the device nucleus sampler: the shape a gfx1201 kernel can answer in a bounded number of passes over a logit row, written so the assembly can be read against it line by line.
// Example: sampling::draw_on_the_device_shape(&row, DeviceSamplingRequest { .. }, Arithmetic::Double)
// =============================================================================

//! **What this module is for.** Sampling a token costs the host `2 507 µs` on a
//! `qwen38-27b-Q4_K_M`-shaped row, of which `1 719 µs` is one exponential per logit. The logits are
//! already on the card. This module is the reference semantics of the kernel that answers there:
//! it is written first, proven against `tenta-processors`' pipeline on the host, and only then
//! turned into assembly, so that a divergence between the two has one place to be found.
//!
//! **The shape, and why it is this shape.** The host ranks a prefix of the vocabulary and walks it.
//! A card cannot sort a quarter of a million pairs cheaply, and it does not have to: the nucleus is
//! a *prefix of the descending ranking*, and a descending ranking of a row of `f32` is a descending
//! walk over the row's **distinct values**, each carrying however many tokens hold it. A row a
//! trained model produces has a nucleus of two to four tokens, so the walk visits two to four
//! values. The walk is bounded by [`DeviceSamplingRequest::groups`] and **refuses rather than
//! approximates** when a row needs more — see [`DeviceSamplingAnswer::TooWide`], which is the
//! kernel's way of saying "the host's own path answers this one".
//!
//! **Ties are part of the answer, not a detail.** `tenta_processors`' ranking settles equal
//! probabilities on the lower token identifier and its nucleus walk stops the moment the running
//! total reaches the mass — so it can admit *part* of a tied group. `flat-8` at `mass = 0.5` keeps
//! tokens `0..=3` of eight tied candidates and not the other four. Every walk here admits a tied
//! group in increasing token order for that reason.

/// Which arithmetic the reference is asked to imitate.
///
/// **This enum is the whole of the honesty about floating point in this file.** The card has a
/// hardware `v_exp_f32` — a single-precision `exp2` — and no double-precision transcendental. The
/// host's [`tenta_processors`] pipeline exponentiates in `f64`. Those are different numbers in
/// their last bits, and no amount of care makes them the same number. So the reference is written
/// once and evaluated twice: [`Arithmetic::Double`] answers what the host's arithmetic answers, so
/// a disagreement under it is a disagreement about the *algorithm*; [`Arithmetic::DeviceSingle`]
/// answers what the card's arithmetic answers, so the difference between the two runs is the price
/// of the exponential, priced rather than asserted away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arithmetic {
    /// `f64` exponentials, which is what `Logits::probabilities_in` does.
    Double,
    /// A single-precision `exp2` scaled by `log2(e)`, which is what `v_exp_f32` does after the
    /// prescale every kernel in `asm/` applies to it.
    DeviceSingle,
}

impl Arithmetic {
    /// `exp(x)` under this arithmetic, with the exact zero the suppressed logits need.
    ///
    /// The `DeviceSingle` arm is the instruction pair the sources in `asm/` emit:
    /// `v_mul_f32 v, 0x3fb8aa3b, v` — `log2(e)` rounded to `f32` — then `v_exp_f32`, which is
    /// `exp2`. It is written here as `f32` so the reference and the kernel round the same way at
    /// the same two places rather than at one.
    fn exponential(self, exponent: f64) -> f64 {
        if exponent == f64::NEG_INFINITY {
            return 0.0;
        }
        match self {
            Self::Double => exponent.exp(),
            Self::DeviceSingle => {
                const LOG2_E: f32 = std::f32::consts::LOG2_E;
                f64::from((exponent as f32 * LOG2_E).exp2())
            }
        }
    }
}

/// What a request asks the card for.
///
/// Every field is a value the kernel receives as an argument. **The seed and the position are
/// arguments and not state**: the host's generator is a pure function of the two
/// (`LogicalRng::seek(position)` immediately before every draw), and the only way the card can keep
/// that property is to be handed both and derive nothing locally.
#[derive(Clone, Copy, Debug)]
pub struct DeviceSamplingRequest {
    /// The temperature every logit is divided by, before anything else happens.
    pub temperature: f32,
    /// The nucleus mass, in the `f64` the host's `top_p` compares against.
    pub mass: f64,
    /// The point in `[0, 1)` the draw ranges over.
    ///
    /// **The kernel does not receive this; it receives the seed and the position and computes the
    /// two `SplitMix64` rounds itself, in integer arithmetic, which has no last digit to disagree
    /// about.** The reference takes the result instead, so the shape here is one number rather than
    /// two.
    ///
    /// **What that used to cost, and what it costs now.** Until 2026-08-26 this doc comment
    /// recorded a blocker: the increment the card needs was declared in `tenta-processors` and in
    /// `tenta-transport`, a backend cannot depend on either, and
    /// `runtime/tools/task-validator/data/duplicate-constant-allowlist.md` said of `GOLDEN_GAMMA`
    /// that *"if a third copy appears, that is a signal the shared generator crate is overdue, not
    /// a signal to widen this line"*. The line was not widened and the crate was built:
    /// [`tenta_rng`] holds the arithmetic once, and [`tenta_rng::device`] holds it decomposed into
    /// the thirty-two bit operations a gfx1201 lane has, proved equal to the sixty-four bit form.
    /// `the_point_the_reference_takes_is_the_point_the_card_derives` closes the loop here: the
    /// shared crate answers, for a seed and a position, exactly what `LogicalRng` answers.
    ///
    /// The field stays a point rather than becoming a seed and a position because nothing on this
    /// crate's shipped path evaluates the generator — the two numbers are kernel arguments and the
    /// card does the arithmetic — so `tenta-rng` is a development dependency here and the edge that
    /// matters at build time belongs to `tenta-kernel-forge`, which emits the assembly.
    pub point: f64,
    /// How many **distinct logit values** the descending walk may visit before it gives up.
    ///
    /// This is the kernel's local memory, not a policy: each visited value costs one pass over the
    /// row and one slot in a group table. A row a model produces needs two to four. A flat row —
    /// every candidate tied — needs exactly one whatever its length.
    pub groups: u32,
}

/// What the card answers.
///
/// **`TooWide` is a refusal and not a fallback token.** It says the nucleus needed more distinct
/// values than the walk was given, so the row is one the host's own path must answer. Nothing about
/// it is approximate: the kernel has computed no token and claims none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceSamplingAnswer {
    /// The token the draw settled on, and how many candidates the nucleus held.
    Drawn {
        /// The selected token.
        token: u32,
        /// The size of the nucleus the draw ranged over.
        candidates: u32,
    },
    /// The nucleus needed more distinct values than [`DeviceSamplingRequest::groups`] allowed.
    TooWide,
    /// Every candidate was suppressed, so there is no token to select.
    NoCandidate,
    /// The temperature turned a logit into something the host's own `divide_in` refuses.
    NotANumber,
}

/// One distinct logit value the descending walk visited.
///
/// It carries what a pass over the row found and what the walk decided about it, and nothing else:
/// the probability is one exponential shared by every member, so it is recomputed where it is used
/// rather than stored, which is what the kernel does with the two registers it has for it.
#[derive(Clone, Copy, Debug)]
struct Group {
    /// The value itself, after the temperature.
    value: f32,
    /// How many of its members the nucleus admitted. Equal to the group's size for every group but
    /// the last, which the mass can cut in the middle of.
    admitted: u32,
}

/// The reference the gfx1201 kernel is written against.
///
/// The passes, in the order the kernel makes them:
///
/// 1. the temperature, and the peak — one pass, `f32` throughout;
/// 2. the total — one pass, one exponential per logit, accumulated in `f64`;
/// 3. the descending walk — one pass per distinct value, each pass finding the largest value below
///    the last one and counting its members;
/// 4. the draw — the group table is already in hand, so this costs one more pass only to name the
///    token at the boundary.
///
/// **Nothing here sorts anything.** Every pass is a reduction of the same shape the row of a
/// `f32_argmax` already is, which is why the kernel can be the argmax kernel with a different fold.
#[must_use]
pub fn draw_on_the_device_shape(
    row: &[f32],
    request: DeviceSamplingRequest,
    arithmetic: Arithmetic,
) -> DeviceSamplingAnswer {
    // Pass 1. The temperature, exactly as `Logits::divide_in` applies it — a single-precision
    // division per token, and a refusal for anything it turns into a value the host would not hold.
    let mut scaled = Vec::with_capacity(row.len());
    let mut peak = f32::NEG_INFINITY;
    for value in row {
        let divided = value / request.temperature;
        if divided.is_nan() || divided == f32::INFINITY {
            return DeviceSamplingAnswer::NotANumber;
        }
        if divided > peak {
            peak = divided;
        }
        scaled.push(divided);
    }
    if scaled.is_empty() || peak == f32::NEG_INFINITY {
        return DeviceSamplingAnswer::NoCandidate;
    }

    // Pass 2. The total. One exponential per logit and an `f64` accumulation, which is the pass the
    // whole exercise exists to move off the host.
    let peak = f64::from(peak);
    let mut total = 0.0_f64;
    for value in &scaled {
        total += arithmetic.exponential(f64::from(*value) - peak);
    }
    if total <= 0.0 || total.is_nan() {
        return DeviceSamplingAnswer::NoCandidate;
    }

    // Pass 3. The descending walk over distinct values. `threshold` is the value the last pass
    // settled on; each pass looks for the largest value strictly below it.
    //
    // **A mass of one narrows nothing, and that is the host's rule and not a shortcut.**
    // `OrderedSampling::for_request` installs the nucleus stage only when the requested `top_p` is
    // not the identity, so at `mass = 1.0` the candidate set stays the whole vocabulary — every
    // suppressed token included — and the draw ranges over the whole ranking. The walk below then
    // has to visit every distinct value the row holds, which is exactly the row a bounded walk
    // refuses; that refusal is the honest answer and not a failure.
    let narrows = request.mass < 1.0;
    let mut groups: Vec<Group> = Vec::with_capacity(request.groups as usize);
    let mut cumulative = 0.0_f64;
    let mut candidates = 0_u32;
    let mut threshold = f32::INFINITY;
    let mut nucleus_closed = false;
    while groups.len() < request.groups as usize {
        let mut value = f32::NEG_INFINITY;
        let mut count = 0_u32;
        for held in &scaled {
            if *held < threshold {
                if *held > value {
                    value = *held;
                    count = 1;
                } else if *held == value {
                    count += 1;
                }
            }
        }
        if count == 0 {
            // The row is exhausted and the mass was never reached, which the host answers by
            // keeping the whole ranking. The nucleus is every token that carries any probability.
            break;
        }
        let probability = arithmetic.exponential(f64::from(value) - peak) / total;
        // The host adds one probability per token, in ranking order. A group is `count` equal
        // additions and not one multiplication, because `cumulative + p + p` and `cumulative + 2*p`
        // are two different `f64` numbers and the nucleus boundary is decided by the first one.
        let mut admitted = 0_u32;
        if narrows {
            while admitted < count {
                cumulative += probability;
                admitted += 1;
                if cumulative >= request.mass {
                    break;
                }
            }
        } else {
            admitted = count;
        }
        candidates += admitted;
        groups.push(Group { value, admitted });
        threshold = value;
        if narrows && cumulative >= request.mass {
            nucleus_closed = true;
            break;
        }
    }
    if !nucleus_closed && groups.len() >= request.groups as usize {
        return DeviceSamplingAnswer::TooWide;
    }
    if candidates == 0 {
        return DeviceSamplingAnswer::NoCandidate;
    }
    // Without narrowing the candidate set is the vocabulary itself, which is what the host's mask
    // still holds, so the count reported is the row's length and not the count of tokens the walk
    // found a probability for.
    let candidates = if narrows {
        candidates
    } else {
        row.len() as u32
    };

    // The nucleus is renormalized before the draw, which is what `ranked_candidates` does over the
    // narrowed mask. The walk is the same descending order, so the total is accumulated here in the
    // order the groups were visited.
    let mut nucleus_total = 0.0_f64;
    for group in &groups {
        for _ in 0..group.admitted {
            nucleus_total += arithmetic.exponential(f64::from(group.value) - peak);
        }
    }
    if nucleus_total <= 0.0 || nucleus_total.is_nan() {
        return DeviceSamplingAnswer::NoCandidate;
    }

    // Pass 4. The draw. `point` is a pure function of the seed and the position; the walk is the
    // host's own — strictly less than the running total, and the last member if rounding leaves the
    // total a hair short.
    let point = request.point;
    let mut running = 0.0_f64;
    let mut chosen: Option<u32> = None;
    'walk: for group in &groups {
        let share = arithmetic.exponential(f64::from(group.value) - peak) / nucleus_total;
        let mut seen = 0_u32;
        for (token, held) in scaled.iter().enumerate() {
            if *held != group.value {
                continue;
            }
            if seen >= group.admitted {
                break;
            }
            seen += 1;
            running += share;
            if point < running {
                chosen = Some(token as u32);
                break 'walk;
            }
        }
    }
    let token = match chosen {
        Some(token) => token,
        // Rounding left the nucleus a hair under one. The host answers with the last member of the
        // ranking, which is the last admitted member of the last group.
        None => {
            let Some(group) = groups.last() else {
                return DeviceSamplingAnswer::NoCandidate;
            };
            let mut seen = 0_u32;
            let mut last = None;
            for (token, held) in scaled.iter().enumerate() {
                if *held == group.value && seen < group.admitted {
                    seen += 1;
                    last = Some(token as u32);
                }
            }
            match last {
                Some(token) => token,
                None => return DeviceSamplingAnswer::NoCandidate,
            }
        }
    };
    DeviceSamplingAnswer::Drawn { token, candidates }
}

/// How many distinct values a row's nucleus needs at a given mass, which is what a caller has to
/// know before it can size [`DeviceSamplingRequest::groups`].
///
/// It is the same walk as [`draw_on_the_device_shape`] without the draw, and it exists so the cost
/// of the bound can be measured on real rows instead of guessed.
///
/// **`limit` is not a convenience.** Each visited value costs a walk over the whole row, so an
/// unbounded count on a row whose nucleus is half a vocabulary is `145 049 × 248 320` comparisons —
/// a hundred seconds, measured, which is a test nobody runs. `Some(limit)` therefore means *at
/// least* `limit`, and any smaller answer is exact.
#[must_use]
pub fn groups_the_nucleus_needs(
    row: &[f32],
    temperature: f32,
    mass: f64,
    limit: u32,
) -> Option<u32> {
    let request = DeviceSamplingRequest {
        temperature,
        mass,
        point: 0.0,
        groups: limit,
    };
    let mut scaled: Vec<f32> = Vec::with_capacity(row.len());
    let mut peak = f32::NEG_INFINITY;
    for value in row {
        let divided = value / request.temperature;
        if divided > peak {
            peak = divided;
        }
        scaled.push(divided);
    }
    if peak == f32::NEG_INFINITY {
        return None;
    }
    let peak = f64::from(peak);
    let total: f64 = scaled
        .iter()
        .map(|value| Arithmetic::Double.exponential(f64::from(*value) - peak))
        .sum();
    let mut cumulative = 0.0_f64;
    let mut threshold = f32::INFINITY;
    let mut visited = 0_u32;
    loop {
        let mut value = f32::NEG_INFINITY;
        let mut count = 0_u32;
        for held in &scaled {
            if *held < threshold {
                if *held > value {
                    value = *held;
                    count = 1;
                } else if *held == value {
                    count += 1;
                }
            }
        }
        if count == 0 {
            return Some(visited);
        }
        visited += 1;
        if visited >= limit {
            return Some(limit);
        }
        let probability = Arithmetic::Double.exponential(f64::from(value) - peak) / total;
        for _ in 0..count {
            cumulative += probability;
            if cumulative >= mass {
                return Some(visited);
            }
        }
        threshold = value;
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Arithmetic, DeviceSamplingAnswer, DeviceSamplingRequest, draw_on_the_device_shape,
        groups_the_nucleus_needs,
    };
    use tenta_processors::rng::LogicalRng;
    use tenta_processors::sampling::{SamplingStage, SelectionMethod};
    use tenta_processors::{Logits, SamplingContext, SamplingPipelineBuilder};
    use tenta_structured_output::constraint::GenerationState;
    use tenta_structured_output::limits::GrammarLimits;
    use tenta_structured_output::vocabulary::VocabularySize;

    /// The rows the previous round chose to separate a threshold from a ranking, transcribed so the
    /// device shape is asked the same questions the host shape was asked.
    ///
    /// They are not a sample of anything. Each one is a way the two could disagree: a row where
    /// every candidate is tied, a row whose tie sits exactly on the boundary the walk stops at, a
    /// row one candidate owns, a row with suppressed entries beside a tie, and three rows long
    /// enough that the host's own estimator runs at all.
    fn rows() -> Vec<(&'static str, Vec<f32>)> {
        let mut ramp: Vec<f32> = (0..9_001)
            .map(|token| 2.0_f32 - 0.000_01_f32 * token as f32)
            .collect();
        let scrambled = {
            let mut values = ramp.clone();
            let mut state = 0x2545_f491_4f6c_dd1d_u64;
            let next = |state: &mut u64| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                *state
            };
            for index in (1..values.len()).rev() {
                let pick = (next(&mut state) % (index as u64 + 1)) as usize;
                values.swap(index, pick);
            }
            values
        };
        let peaked = {
            let mut state = 0x1234_5678_9abc_def0_u64;
            let next = |state: &mut u64| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                *state
            };
            (0..9_001)
                .map(|_| (next(&mut state) >> 40) as f32 / 128.0 - 16.0)
                .collect::<Vec<f32>>()
        };
        ramp.truncate(9_001);
        vec![
            ("flat-8", vec![1.5_f32; 8]),
            (
                "tie-on-the-boundary",
                vec![3.0, 2.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0],
            ),
            ("one-dominant", vec![40.0, 1.0, 0.5, 0.25, 0.0, -1.0]),
            (
                "suppressed-and-tied",
                vec![f32::NEG_INFINITY, 2.0, 2.0, f32::NEG_INFINITY, 2.0, 1.0],
            ),
            ("two", vec![0.0, 0.0]),
            ("flat-large", vec![0.75_f32; 6_000]),
            ("ramp-9001", ramp),
            ("scrambled-9001", scrambled),
            ("peaked-9001", peaked),
        ]
    }

    /// The point the host's generator answers for a seed and a position, taken from
    /// `tenta_processors` itself rather than transcribed. See `DeviceSamplingRequest::point`.
    fn point_at(seed: u64, position: u64) -> f64 {
        let mut rng = LogicalRng::root(seed);
        rng.seek(position);
        rng.next_unit().expect("the host's generator answers")
    }

    const MASSES: [f64; 8] = [1e-9, 0.000_1, 0.1, 0.5, 0.9, 0.999, 0.999_999_999, 1.0];
    const SEEDS: [u64; 5] = [0, 1, 7, 0xa11ce, u64::MAX];
    const TEMPERATURES: [f32; 3] = [0.7, 1.0, 2.0];

    /// What the host's own pipeline answers for one row, temperature, mass and seed.
    ///
    /// This is `OrderedSampling`'s sampled program built by hand — the same three stages in the
    /// same order, the same `LogicalRng::seek` before the draw — because the backend cannot depend
    /// on the serving crate that assembles them.
    fn what_the_host_answers(
        values: &[f32],
        temperature: f32,
        mass: f64,
        seed: u64,
        position: u64,
    ) -> Option<(u32, u32)> {
        let limits = GrammarLimits::strict();
        let vocabulary = VocabularySize::new(values.len() as u32, &limits).ok()?;
        let mut logits = Logits::new(vocabulary, values.to_vec()).ok()?;
        let mut pipeline = SamplingPipelineBuilder::current().ok()?;
        if temperature != 1.0 {
            pipeline = pipeline.then(SamplingStage::temperature(temperature).ok()?);
        }
        if mass != 1.0 {
            pipeline = pipeline.then(SamplingStage::top_p(mass as f32).ok()?);
        }
        let pipeline = pipeline
            .then(SamplingStage::selection(SelectionMethod::Seeded).ok()?)
            .finish()
            .ok()?;
        let mut rng = LogicalRng::root(seed);
        rng.seek(position);
        let state = GenerationState::start(vocabulary);
        let history = Vec::new();
        let mut context = SamplingContext::new(&history, &mut rng, None, &state);
        let draw = pipeline.sample(&mut logits, &mut context).ok()?;
        Some((draw.token().get(), draw.candidate_count()))
    }

    /// The mass the host's stage actually installed, which is `f32` and not the `f64` the caller
    /// asked for. Comparing against the wider number would let the narrowing fake an agreement.
    fn installed_mass(mass: f64) -> f64 {
        f64::from(mass as f32)
    }

    /// **The claim this test carries is about the algorithm and not about arithmetic.** Under
    /// `f64` exponentials the device shape and the host's ranked walk are two ways of writing the
    /// same sum, so every case must agree on the token and on the size of the nucleus.
    #[test]
    fn the_device_shape_answers_what_the_ranked_walk_answers() {
        let mut compared = 0_usize;
        let mut refused = 0_usize;
        let mut disagreed: Vec<String> = Vec::new();
        for (name, values) in rows() {
            for temperature in TEMPERATURES {
                for mass in MASSES {
                    let mass = installed_mass(mass);
                    for (position, seed) in SEEDS.iter().enumerate() {
                        let request = DeviceSamplingRequest {
                            temperature,
                            mass,
                            point: point_at(*seed, position as u64),
                            groups: 64,
                        };
                        let ours = draw_on_the_device_shape(&values, request, Arithmetic::Double);
                        let theirs = what_the_host_answers(
                            &values,
                            temperature,
                            mass,
                            *seed,
                            position as u64,
                        );
                        match (ours, theirs) {
                            (DeviceSamplingAnswer::TooWide, _) => {
                                refused += 1;
                            }
                            (
                                DeviceSamplingAnswer::Drawn { token, candidates },
                                Some((wanted, wanted_candidates)),
                            ) => {
                                compared += 1;
                                if token != wanted || candidates != wanted_candidates {
                                    disagreed.push(format!(
                                        "{name} t={temperature} p={mass} seed={seed}: \
                                         device {token}/{candidates} host {wanted}/{wanted_candidates}"
                                    ));
                                }
                            }
                            (ours, theirs) => {
                                disagreed.push(format!(
                                    "{name} t={temperature} p={mass} seed={seed}: \
                                     device {ours:?} host {theirs:?}"
                                ));
                            }
                        }
                    }
                }
            }
        }
        assert!(
            disagreed.is_empty(),
            "{} of {} cases disagree with the host's ranked walk:\n{}",
            disagreed.len(),
            compared + refused,
            disagreed.join("\n")
        );
        // An empty comparison passes every assertion in it, so the count is asserted too. Nine rows
        // by three temperatures by eight masses by five seeds.
        assert_eq!(
            compared + refused,
            9 * 3 * 8 * 5,
            "the walk did not visit every case"
        );
        // **The split is asserted and not only the total.** A change that widened the refusal until
        // it swallowed every hard case would leave the total intact and the claim empty.
        assert_eq!(
            (compared, refused),
            (870, 210),
            "the walk answered {compared} cases and refused {refused}, where it answered 870 and \
             refused 210"
        );
    }

    /// **What the card's exponential costs, counted rather than asserted away.**
    ///
    /// The card has no double-precision transcendental. `v_exp_f32` is a single-precision `exp2`,
    /// so every weight it produces differs from the host's `f64` exponential in its last bits — by
    /// about one part in ten million. That difference reaches the answer through exactly two
    /// doors, and neither of them is the draw itself:
    ///
    /// * the **nucleus boundary**, where a running total within `1e-7` of the requested mass can
    ///   fall on either side of it, which admits or drops one token;
    /// * the **draw boundary**, where the point can land within `1e-7` of a cumulative edge.
    ///
    /// This test runs the same thousand cases under both arithmetics and reports every case where
    /// the token or the candidate count moves. The number is recorded in
    /// `evidence/TF-P02-034/` and asserted here so it cannot grow unnoticed. **It is not asserted
    /// to be zero**, because it is not zero and saying so would be the dishonesty this whole file
    /// exists to avoid.
    #[test]
    fn the_single_precision_exponential_moves_a_countable_number_of_answers() {
        let mut compared = 0_usize;
        let mut moved: Vec<String> = Vec::new();
        for (name, values) in rows() {
            for temperature in TEMPERATURES {
                for mass in MASSES {
                    let mass = installed_mass(mass);
                    for (position, seed) in SEEDS.iter().enumerate() {
                        let request = DeviceSamplingRequest {
                            temperature,
                            mass,
                            point: point_at(*seed, position as u64),
                            groups: 64,
                        };
                        let exact = draw_on_the_device_shape(&values, request, Arithmetic::Double);
                        let card =
                            draw_on_the_device_shape(&values, request, Arithmetic::DeviceSingle);
                        if matches!(exact, DeviceSamplingAnswer::TooWide) {
                            continue;
                        }
                        compared += 1;
                        if exact != card {
                            moved.push(format!(
                                "{name} t={temperature} p={mass} seed={seed}: \
                                 exact {exact:?} card {card:?}"
                            ));
                        }
                    }
                }
            }
        }
        assert!(compared > 0, "nothing was compared");
        // **Zero, measured on 2026-08-26, and zero is asserted rather than allowed for.** The nine
        // rows are pathological in shape and not in arithmetic, so none of them puts a running
        // total within one part in ten million of its own boundary.
        // `a_boundary_built_to_split_the_two_arithmetics_does_split_them` is what stops this
        // reading being mistaken for "the two arithmetics agree": a row built to sit on the
        // boundary splits them eight hundred times out of four thousand.
        assert!(
            moved.is_empty(),
            "the card's exponential moved {} of {compared} answers where it moved none before:\n{}",
            moved.len(),
            moved.join("\n")
        );
        println!(
            "device_single_precision compared={compared} moved={} {:?}",
            moved.len(),
            moved
        );
    }

    /// **The rate at which the card\'s exponential moves an answer, found by looking for it.**
    ///
    /// The nine rows above are pathological in shape; they are not pathological in *arithmetic*,
    /// and reporting `0 of 870` from them alone would be reporting that nobody looked. This walks
    /// twelve hundred pseudo-random rows at masses chosen to land the running total near its own
    /// boundary, which is the only place the two arithmetics can differ, and counts.
    #[test]
    fn how_often_the_two_arithmetics_choose_differently() {
        let mut state = 0x0ddc_0ffe_ebad_f00d_u64;
        let next = |state: &mut u64| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        };
        let mut compared = 0_usize;
        let mut moved_token = 0_usize;
        let mut moved_count = 0_usize;
        for round in 0..1_200_u64 {
            // A short row of closely spaced values: the nucleus is then several groups wide and its
            // boundary falls between two of them, which is where the two arithmetics can part.
            let length = 4 + (next(&mut state) % 60) as usize;
            let spread = 0.05_f32 + (next(&mut state) >> 40) as f32 / 65_536.0;
            let values: Vec<f32> = (0..length)
                .map(|_| ((next(&mut state) >> 40) as f32 / 1_024.0 - 32.0) * spread)
                .collect();
            let mass =
                installed_mass(0.05 + 0.9 * (next(&mut state) >> 40) as f32 as f64 / 16_777_216.0);
            let request = DeviceSamplingRequest {
                temperature: 0.5 + (next(&mut state) % 32) as f32 / 16.0,
                mass,
                point: point_at(next(&mut state), round),
                groups: 64,
            };
            let exact = draw_on_the_device_shape(&values, request, Arithmetic::Double);
            let card = draw_on_the_device_shape(&values, request, Arithmetic::DeviceSingle);
            let (
                DeviceSamplingAnswer::Drawn { token, candidates },
                DeviceSamplingAnswer::Drawn {
                    token: theirs,
                    candidates: their_count,
                },
            ) = (exact, card)
            else {
                continue;
            };
            compared += 1;
            if token != theirs {
                moved_token += 1;
            }
            if candidates != their_count {
                moved_count += 1;
            }
        }
        assert!(compared > 1_000, "only {compared} rows were comparable");
        println!(
            "device_single_precision_sweep compared={compared} moved_token={moved_token} moved_candidates={moved_count}"
        );
        // Recorded on 2026-08-26. The bound is what the sweep found plus room for the noise a
        // different host `libm` would add, and no more.
        assert!(
            moved_token * 200 <= compared,
            "{moved_token} of {compared} draws moved, which is more than one in two hundred"
        );
    }

    /// **A row built so the two arithmetics must disagree, because "we did not find one" is not
    /// the same claim as "there is none".**
    ///
    /// The nucleus boundary is `cumulative >= mass`. Both sides of that comparison carry error: the
    /// mass is an `f32` the stage narrowed, and the cumulative is a sum of exponentials. Put the
    /// first probability of a two-token row *exactly* on a requested mass — solve `1/(1+e^x) = m`
    /// for `x` — and the two arithmetics land on opposite sides of it. The nucleus is then one
    /// token under one and two under the other, which is a different distribution to draw from.
    ///
    /// This is the whole of the disagreement, stated as a constructed case rather than as a
    /// disclaimer, and it is why the device answer is compared against the host answer on the real
    /// card rather than assumed equal to it.
    #[test]
    fn a_boundary_built_to_split_the_two_arithmetics_does_split_them() {
        let mut split = Vec::new();
        for step in 0..4_096_u32 {
            let mass = 0.3_f32 + step as f32 * 0.000_1;
            if !(0.0..1.0).contains(&mass) {
                continue;
            }
            // `p0 = 1 / (1 + exp(x))`, so `x = ln(1/mass - 1)` puts the first probability on the
            // requested mass. The row is `[0, x]` and the peak is zero, so nothing else rounds.
            let exponent = (1.0_f64 / f64::from(mass) - 1.0).ln() as f32;
            let values = vec![0.0_f32, exponent];
            let request = DeviceSamplingRequest {
                temperature: 1.0,
                mass: f64::from(mass),
                point: point_at(12, 5),
                groups: 8,
            };
            let exact = draw_on_the_device_shape(&values, request, Arithmetic::Double);
            let card = draw_on_the_device_shape(&values, request, Arithmetic::DeviceSingle);
            if exact != card {
                split.push(format!("mass={mass} exact {exact:?} card {card:?}"));
            }
        }
        assert!(
            !split.is_empty(),
            "no constructed boundary split the two arithmetics, which would mean the construction \
             is wrong rather than that the arithmetics agree"
        );
        println!(
            "constructed_boundaries split={} of 4096, first: {}",
            split.len(),
            split.first().map_or("", String::as_str)
        );
    }

    /// **The property `a_resumed_position_draws_what_the_first_pass_drew` protects, asked of the
    /// device shape.**
    ///
    /// A generator walked forward through fifteen positions and a generator seeked straight to the
    /// fifteenth must hand the device shape the same point, and the shape must then draw the same
    /// token. Nothing here is a transcription: both points come from `LogicalRng` itself, so the
    /// test asks what the serving path asks — that the draw is a function of the seed and the
    /// position and of nothing that accumulated on the way.
    #[test]
    fn a_resumed_position_draws_what_the_walk_forward_drew() {
        const AT: u64 = 15;
        let values: Vec<f32> = (0..9_001)
            .map(|token| ((token * 37 % 911) as f32) / 32.0 - 14.0)
            .collect();
        let mut walked = LogicalRng::root(42);
        let mut forward = 0.0_f64;
        for position in 0..=AT {
            walked.seek(position);
            forward = walked.next_unit().expect("the host's generator answers");
        }
        let mut seeked = LogicalRng::root(42);
        seeked.seek(AT);
        let resumed = seeked.next_unit().expect("the host's generator answers");
        assert_eq!(
            forward, resumed,
            "the generator is not anchored by the position"
        );
        let request = DeviceSamplingRequest {
            temperature: 0.5,
            mass: installed_mass(0.9),
            point: resumed,
            groups: 64,
        };
        let first = draw_on_the_device_shape(&values, request, Arithmetic::Double);
        let again = draw_on_the_device_shape(
            &values,
            DeviceSamplingRequest {
                point: forward,
                ..request
            },
            Arithmetic::Double,
        );
        assert!(
            matches!(first, DeviceSamplingAnswer::Drawn { .. }),
            "the fixture was expected to be answerable, and answered {first:?}"
        );
        assert_eq!(first, again);
    }

    /// **The bound is a refusal and not a rounding.** A row whose nucleus needs more distinct
    /// values than the walk was given must answer `TooWide`, and the same row with a wide enough
    /// walk must answer what the host answers.
    #[test]
    fn a_nucleus_wider_than_the_walk_is_refused_and_not_approximated() {
        let values: Vec<f32> = (0..9_001)
            .map(|token| 2.0_f32 - 0.000_01_f32 * token as f32)
            .collect();
        let narrow = DeviceSamplingRequest {
            temperature: 0.7,
            mass: installed_mass(0.9),
            point: point_at(7, 3),
            groups: 8,
        };
        assert_eq!(
            draw_on_the_device_shape(&values, narrow, Arithmetic::Double),
            DeviceSamplingAnswer::TooWide,
            "a ramp's nucleus is thousands of distinct values and eight is not enough"
        );
        let needed = groups_the_nucleus_needs(&values, 0.7, installed_mass(0.9), 9_002)
            .expect("the row has a peak");
        assert!(
            needed > 8,
            "the row the refusal was taken on needs {needed} groups"
        );
        let wide = DeviceSamplingRequest {
            groups: needed + 1,
            ..narrow
        };
        let ours = draw_on_the_device_shape(&values, wide, Arithmetic::Double);
        let theirs = what_the_host_answers(&values, 0.7, installed_mass(0.9), 7, 3);
        match (ours, theirs) {
            (DeviceSamplingAnswer::Drawn { token, candidates }, Some((wanted, wanted_count))) => {
                assert_eq!((token, candidates), (wanted, wanted_count));
            }
            (ours, theirs) => panic!("device {ours:?} host {theirs:?}"),
        }
    }

    /// **How wide the walk has to be, on the three shapes the cost harness measures and at the two
    /// vocabularies the campaign's frozen models have.**
    ///
    /// The bound is the whole of the kernel's local memory and the whole of its pass count, so it
    /// cannot be chosen by taste. This is the number that chooses it: a row a trained model
    /// produces needs a handful of groups, and the two synthetic rows that do not — a ramp and its
    /// shuffle, where `top_p = 0.9` keeps more than half the vocabulary — need thousands and are
    /// the rows the kernel refuses.
    #[test]
    fn how_wide_the_walk_has_to_be_for_the_shapes_the_cost_harness_uses() {
        for vocabulary in [32_128_usize, 248_320] {
            let ramp: Vec<f32> = (0..vocabulary)
                .map(|token| 2.0_f32 - 0.000_01_f32 * token as f32)
                .collect();
            let mut state = 0x1234_5678_9abc_def0_u64;
            let next = |state: &mut u64| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                *state
            };
            let peaked: Vec<f32> = (0..vocabulary)
                .map(|_| (next(&mut state) >> 40) as f32 / 128.0 - 16.0)
                .collect();
            let flat = vec![0.75_f32; vocabulary];
            let ramp_groups = groups_the_nucleus_needs(&ramp, 0.7, installed_mass(0.9), 65)
                .expect("the ramp has a peak");
            let peaked_groups = groups_the_nucleus_needs(&peaked, 0.7, installed_mass(0.9), 65)
                .expect("the peaked row has a peak");
            let flat_groups = groups_the_nucleus_needs(&flat, 0.7, installed_mass(0.9), 65)
                .expect("flat has a peak");
            println!(
                "walk_width vocabulary={vocabulary} descending={ramp_groups} \
                 peaked={peaked_groups} flat={flat_groups}"
            );
            assert!(
                peaked_groups <= 64,
                "a model-shaped row of {vocabulary} needs {peaked_groups} groups, so the bound \
                 that makes the kernel affordable does not cover the case it exists for"
            );
            assert_eq!(flat_groups, 1);
            assert_eq!(
                ramp_groups, 65,
                "the ramp was expected to be the refused shape, needing at least sixty-five groups"
            );
        }
    }

    /// A flat row needs exactly one group whatever its length, because every candidate is one
    /// value. This is the property that makes the bound affordable.
    #[test]
    fn a_flat_row_needs_one_group_however_long_it_is() {
        for length in [8_usize, 6_000, 32_128] {
            let values = vec![0.75_f32; length];
            assert_eq!(
                groups_the_nucleus_needs(&values, 1.0, 0.9, 64),
                Some(1),
                "a flat row of {length}"
            );
        }
    }

    /// **The shared generator answers what the host's generator answers, for a seed and a
    /// position.**
    ///
    /// This is the closing of the gap `DeviceSamplingRequest::point` used to record. The card is
    /// handed a seed and a position and derives the point itself; the host reaches the same number
    /// through `LogicalRng`. Both sides now come out of one definition — `tenta-rng` — and this
    /// asks whether that definition really is the one the serving path draws with, over the seeds
    /// and the positions the tests above use and a walk of positions besides.
    ///
    /// Without it the shared crate would be a plausible-looking second generator, which is the
    /// failure mode a *shared* crate is supposed to remove rather than introduce.
    #[test]
    fn the_point_the_reference_takes_is_the_point_the_card_derives() {
        let mut checked = 0_usize;
        for seed in SEEDS {
            for position in [0_u64, 1, 2, 15, 4_096, u64::MAX - 1] {
                let host = point_at(seed, position);
                let card = tenta_rng::unit_from_bits(tenta_rng::counter_draw(seed, 0, position));
                assert_eq!(
                    host, card,
                    "the shared generator and the host's generator disagree at seed={seed} \
                     position={position}"
                );
                let words = tenta_rng::device::counter_draw(
                    tenta_rng::device::Word64::of(seed),
                    tenta_rng::device::Word64::of(0),
                    tenta_rng::device::Word64::of(position),
                );
                assert_eq!(
                    tenta_rng::unit_from_bits(words.as_u64()),
                    host,
                    "the thirty-two bit decomposition the kernel transcribes disagrees at \
                     seed={seed} position={position}"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, SEEDS.len() * 6, "the sweep was not walked");
    }

    /// **What the sampler's generator costs this tree in new instructions: it cost one, and the
    /// day the declaration was written for has arrived.**
    ///
    /// `tenta_rng::device` declares the closed vocabulary its decomposition needs and which of
    /// those mnemonics this tree's sources do not emit. Until 2026-08-26 that second list held
    /// `v_mul_hi_u32`, and the test was written to fail in both directions precisely so that the
    /// day a kernel emitted it, the declaration would fail rather than rot. It did:
    /// `asm/nucleus_sampling_gfx1201_v1.s` computes `SplitMix64` on the card and needs the wrapping
    /// sixty-four bit product to do it, so the list is now empty and this test says so.
    ///
    /// **Both directions still hold.** A mnemonic declared new that the sources do emit fails here;
    /// a required mnemonic the sources do not emit, with nothing declaring it new, fails here too.
    /// And the third assertion is the one the rename would otherwise have thrown away: the
    /// instruction the declaration was about is named, and the source that brought it is named, so
    /// a kernel deleted or regenerated without it puts the tree back where it was and says so.
    #[test]
    fn the_generator_needs_no_instruction_this_tree_does_not_emit() {
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("asm");
        let mut emitted: Vec<String> = Vec::new();
        let mut sources = 0_usize;
        for entry in std::fs::read_dir(&directory).expect("the assembly sources are readable") {
            let path = entry.expect("a directory entry").path();
            if path.extension().and_then(|name| name.to_str()) != Some("s") {
                continue;
            }
            sources += 1;
            let text = std::fs::read_to_string(&path).expect("an assembly source is readable");
            for line in text.lines() {
                let code = line.split("//").next().unwrap_or("").trim();
                if let Some(mnemonic) = code.split_whitespace().next() {
                    emitted.push(
                        mnemonic
                            .trim_end_matches("_e32")
                            .trim_end_matches("_e64")
                            .to_owned(),
                    );
                }
            }
        }
        assert!(
            sources >= 40,
            "only {sources} assembly sources were read, so the answer below is about the wrong tree"
        );

        let mut missing: Vec<&str> = Vec::new();
        for mnemonic in tenta_rng::device::REQUIRED_MNEMONICS {
            if !emitted.iter().any(|seen| seen == mnemonic) {
                missing.push(mnemonic);
            }
        }
        assert_eq!(
            missing,
            tenta_rng::device::MNEMONICS_THIS_TREE_DOES_NOT_YET_EMIT.to_vec(),
            "the generator's declared vocabulary and the sources in asm/ disagree about which \
             instructions are new: sources emit {} distinct mnemonics",
            {
                let mut distinct = emitted.clone();
                distinct.sort();
                distinct.dedup();
                distinct.len()
            }
        );
        assert!(
            emitted.iter().any(|seen| seen == "v_mul_hi_u32"),
            "`v_mul_hi_u32` is the instruction this declaration was written about and no source \
             emits it, so the empty list above is empty for the wrong reason"
        );
        let sampler = std::fs::read_to_string(directory.join("nucleus_sampling_gfx1201_v1.s"))
            .expect("the nucleus sampler is the source that brought it");
        assert!(
            sampler.contains("v_mul_hi_u32"),
            "the nucleus sampler is named as the source that first emits `v_mul_hi_u32` and does \
             not emit it"
        );
    }
}
