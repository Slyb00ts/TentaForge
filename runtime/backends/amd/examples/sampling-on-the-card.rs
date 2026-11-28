// =============================================================================
// File: sampling-on-the-card.rs
// Description: Runs the gfx1201 nucleus sampler on the real card against the exact reference it was written from, on the rows built to separate a threshold from a ranking, and prices one draw beside the host's own.
// Example: cargo run --release -p tenta-backend-amd --features amd --example sampling-on-the-card
// =============================================================================

//! **What this example is for.** `backends/amd/src/kernels/sampling.rs` is the exact reference the
//! kernel was written against, proven on the host over 1 080 cases. This runs the kernel itself, on
//! the board, over the same rows and the same temperatures, masses and seeds, and reports three
//! numbers rather than one:
//!
//! * how often the card agrees with the reference evaluated under [`Arithmetic::DeviceSingle`] —
//!   the arithmetic the card is *modelled* to have;
//! * how often it agrees with [`Arithmetic::Double`] — the arithmetic the host really uses;
//! * and where the two part, because they do part, and §5 of
//!   `evidence/TF-P02-034/sampling-on-the-card.md` says so in advance.
//!
//! **The hardware `v_exp_f32` is a third number again.** `Arithmetic::DeviceSingle` is `exp2f`
//! from the host's own `libm` with the `f32` prescale the kernel applies; the instruction is within
//! about one unit in the last place of that, and this is the run that says how often that last
//! place reaches the answer.
//!
//! **Diagnostic, and declared as such.** Nothing here is on a measured path, no threshold moves on
//! it, and the timings below are the harness's own `Duration` around a submission.

use std::io;
use std::time::Duration;

use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{
    DispatchRunner, SAMPLING_ANSWER_BYTES, SAMPLING_STATE_BYTES, SAMPLING_STATUS_DRAWN,
    SAMPLING_STATUS_NO_CANDIDATE, SAMPLING_STATUS_NOT_A_NUMBER, SAMPLING_STATUS_TOO_WIDE,
    sampling_plan, sampling_scaled_elements,
};
use tenta_backend_amd::kernels::sampling::{
    Arithmetic, DeviceSamplingAnswer, DeviceSamplingRequest, draw_on_the_device_shape,
};
use tenta_backend_amd::memory::MemoryBuffer;
use tenta_processors::rng::LogicalRng;

/// The masses, temperatures and seeds `the_device_shape_answers_what_the_ranked_walk_answers`
/// sweeps, transcribed so the card is asked the same questions the reference was asked.
const MASSES: [f64; 8] = [1e-9, 0.000_1, 0.1, 0.5, 0.9, 0.999, 0.999_999_999, 1.0];
const SEEDS: [u64; 5] = [0, 1, 7, 0xa11ce, u64::MAX];
const TEMPERATURES: [f32; 3] = [0.7, 1.0, 2.0];
/// Distinct values the walk may visit. Eight is the table's height; the reference is asked for the
/// same bound so a refusal on one side is a refusal on the other.
const WALK: u32 = 8;

/// The rows the previous round chose to separate a threshold from a ranking.
///
/// Each one is a way the two could disagree: every candidate tied, a tie sitting exactly where the
/// walk stops, a row one candidate owns, suppressed entries beside a tie, and three rows long
/// enough that the host's own estimator runs at all.
fn rows() -> Vec<(&'static str, Vec<f32>)> {
    let scramble = |values: &[f32], seed: u64| {
        let mut values = values.to_vec();
        let mut state = seed;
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
    let ramp: Vec<f32> = (0..9_001)
        .map(|token| 2.0_f32 - 0.000_01_f32 * token as f32)
        .collect();
    let scrambled = scramble(&ramp, 0x2545_f491_4f6c_dd1d);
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

/// A row shaped like the one a trained model of each frozen vocabulary produces.
fn model_shaped(vocabulary: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let next = |state: &mut u64| {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    };
    // The `peaked` shape `step19-sampling-cost.md` §1 measured a nucleus of four on: a spread wide
    // enough that a softmax at `t = 0.7` leaves the mass on a handful of tokens, which is the shape
    // a trained model's logits have and a uniform row does not.
    (0..vocabulary)
        .map(|_| (next(&mut state) >> 40) as f32 / 128.0 - 16.0)
        .collect()
}

/// The point the host's generator answers for a seed and a position, taken from the generator
/// itself rather than transcribed. The card is handed the seed and the position and derives this
/// number on its own, so an agreement here is an agreement about the arithmetic too.
fn point_at(seed: u64, position: u64) -> f64 {
    let mut rng = LogicalRng::root(seed);
    rng.seek(position);
    rng.next_unit().expect("the host's generator answers")
}

fn write_floats(buffer: &mut MemoryBuffer, values: &[f32]) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    buffer.write(0, &bytes)
}

/// Everything one row needs on the card, allocated once and reused for every case over it.
struct Board {
    logits: MemoryBuffer,
    scaled: MemoryBuffer,
    state: MemoryBuffer,
    answer: MemoryBuffer,
}

impl Board {
    fn open(runner: &DispatchRunner, values: &[f32]) -> io::Result<Self> {
        let mut logits = runner.allocate_device((values.len() * 4) as u64)?;
        write_floats(&mut logits, values)?;
        let scaled = runner.allocate_device((sampling_scaled_elements(values.len()) * 4) as u64)?;
        let state = runner.allocate_device(SAMPLING_STATE_BYTES as u64)?;
        let answer = runner.allocate(SAMPLING_ANSWER_BYTES)?;
        Ok(Self {
            logits,
            scaled,
            state,
            answer,
        })
    }

    /// One draw, and what the card said. The answer word is armed with a value outside every
    /// vocabulary first, so a pass that never ran reads back as a refusal and not as token zero.
    fn draw(
        &mut self,
        runner: &mut DispatchRunner,
        length: usize,
        temperature: f32,
        mass: f64,
        seed: u64,
        position: u64,
    ) -> io::Result<(DeviceSamplingAnswer, Duration)> {
        self.answer
            .write(0, &[0xff_u8; SAMPLING_ANSWER_BYTES as usize])?;
        let plan = sampling_plan(
            self.logits.va(),
            self.scaled.va(),
            self.state.va(),
            self.answer.va(),
            length,
            WALK,
            temperature,
            mass,
            seed,
            position,
        )
        .map_err(io::Error::other)?;
        let spent = runner.submit(&plan)?;
        let mut raw = [0_u8; SAMPLING_ANSWER_BYTES as usize];
        self.answer.read(0, &mut raw)?;
        let word = |at: usize| u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
        let answer = match word(8) {
            SAMPLING_STATUS_DRAWN => DeviceSamplingAnswer::Drawn {
                token: word(0),
                candidates: word(4),
            },
            SAMPLING_STATUS_TOO_WIDE => DeviceSamplingAnswer::TooWide,
            SAMPLING_STATUS_NO_CANDIDATE => DeviceSamplingAnswer::NoCandidate,
            SAMPLING_STATUS_NOT_A_NUMBER => DeviceSamplingAnswer::NotANumber,
            other => {
                return Err(io::Error::other(format!(
                    "the card answered a status of {other:#x}, which is no status this kernel writes"
                )));
            }
        };
        Ok((answer, spent))
    }
}

/// The mass the host's stage installs, which is `f32` and not the `f64` a caller asks for.
fn installed_mass(mass: f64) -> f64 {
    f64::from(mass as f32)
}

fn main() -> io::Result<()> {
    let mut runner = DispatchRunner::open()?;
    println!("sampling-on-the-card measured_path=diagnostic walk={WALK}");

    let conformance = std::env::var_os("TENTA_SAMPLING_COST_ONLY").is_none();
    let mut compared = 0_usize;
    let mut agreed_single = 0_usize;
    let mut agreed_double = 0_usize;
    let mut single_only = Vec::new();
    let mut both = Vec::new();

    for (name, values) in rows()
        .into_iter()
        .take(if conformance { usize::MAX } else { 0 })
    {
        let mut board = Board::open(&runner, &values)?;
        for temperature in TEMPERATURES {
            for mass in MASSES {
                let mass = installed_mass(mass);
                for (position, seed) in SEEDS.iter().enumerate() {
                    let request = DeviceSamplingRequest {
                        temperature,
                        mass,
                        point: point_at(*seed, position as u64),
                        groups: WALK,
                    };
                    let modelled =
                        draw_on_the_device_shape(&values, request, Arithmetic::DeviceSingle);
                    let exact = draw_on_the_device_shape(&values, request, Arithmetic::Double);
                    let (card, _) = board.draw(
                        &mut runner,
                        values.len(),
                        temperature,
                        mass,
                        *seed,
                        position as u64,
                    )?;
                    compared += 1;
                    if card == modelled {
                        agreed_single += 1;
                    }
                    if card == exact {
                        agreed_double += 1;
                    }
                    if card != modelled {
                        let entry = format!(
                            "{name} t={temperature} p={mass} seed={seed}: card {card:?} \
                             modelled {modelled:?} exact {exact:?}"
                        );
                        if card == exact {
                            single_only.push(entry);
                        } else {
                            both.push(entry);
                        }
                    }
                }
            }
        }
    }

    // **And the two vocabularies a request really has.** Everything above is at most nine thousand
    // and one elements, which is one workgroup's run and change; a frozen model's row is a hundred
    // and twenty-eight kilobytes or a megabyte, spread over sixty-four runs of sixteen elements a
    // thread. The geometry that carries a token from a slot back to an index is only exercised at
    // that size, so it is exercised at that size.
    let mut long_compared = 0_usize;
    let mut long_agreed = 0_usize;
    if conformance {
        for (name, vocabulary) in [
            ("bielik-11b-Q4_K_M", 32_128_usize),
            ("qwen38-27b-Q4_K_M", 248_320),
        ] {
            let values = model_shaped(vocabulary, 0x1234_5678_9abc_def0);
            let mut board = Board::open(&runner, &values)?;
            for temperature in TEMPERATURES {
                for mass in [0.5_f64, 0.9, 0.999] {
                    let mass = installed_mass(mass);
                    for (position, seed) in SEEDS.iter().take(2).enumerate() {
                        let request = DeviceSamplingRequest {
                            temperature,
                            mass,
                            point: point_at(*seed, position as u64),
                            groups: WALK,
                        };
                        let modelled =
                            draw_on_the_device_shape(&values, request, Arithmetic::DeviceSingle);
                        let (card, _) = board.draw(
                            &mut runner,
                            vocabulary,
                            temperature,
                            mass,
                            *seed,
                            position as u64,
                        )?;
                        long_compared += 1;
                        if card == modelled {
                            long_agreed += 1;
                        } else {
                            println!(
                                "moved {name} t={temperature} p={mass} seed={seed}: \
                                 card {card:?} modelled {modelled:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    println!(
        "conformance compared={compared} agrees_with_device_single={agreed_single} \
         agrees_with_double={agreed_double}"
    );
    println!("conformance_at_model_scale compared={long_compared} agrees={long_agreed}");
    for entry in single_only.iter().chain(both.iter()).take(24) {
        println!("moved {entry}");
    }
    println!(
        "moved_total against_modelled={} against_exact={}",
        compared - agreed_single,
        compared - agreed_double
    );

    the_scaled_row_is_the_hosts_own_division(&mut runner)?;

    if std::env::var_os("TENTA_SAMPLING_NO_COST").is_some() {
        return Ok(());
    }
    packet_price(&mut runner)?;
    inside_a_plan(&mut runner)?;
    cost(&mut runner)?;
    Ok(())
}

/// What a barriered packet costs in a plan of this length, measured rather than carried over.
///
/// **The estimate this kernel was written against priced a packet at `2.04 us`**, from
/// `TF-P02-038` §3 — a packet inside a decode plan of several hundred, where the queue is already
/// full. A sampler is four to five packets on their own, and whether a packet costs the same there
/// is a question the estimate did not ask. This asks it twice: once with the shipped greedy scan,
/// which is one workgroup, and once with a pass of this kernel, which is sixty-four. The slope of
/// each line is the packet's price.
fn packet_price(runner: &mut DispatchRunner) -> io::Result<()> {
    use tenta_backend_amd::kernels::qwen::argmax_arguments;
    const PASSES: usize = 128;
    let values: Vec<f32> = (0..32).map(|token| token as f32).collect();
    let board = Board::open(runner, &values)?;
    let selection = runner.allocate(4)?;

    let mut greedy = Vec::new();
    for _ in 0..8 {
        greedy.push(Dispatch {
            program: Program::F32Argmax,
            barrier: true,
            workgroups: 1,
            arguments: argmax_arguments(selection.va(), board.logits.va(), 32),
        });
    }
    let sampler = sampling_plan(
        board.logits.va(),
        board.scaled.va(),
        board.state.va(),
        board.answer.va(),
        32,
        5,
        0.7,
        0.9,
        7,
        0,
    )
    .map_err(io::Error::other)?;

    for (name, plan) in [
        ("argmax-1-workgroup", &greedy),
        ("sampler-64-workgroups", &sampler),
    ] {
        let mut line = String::new();
        let mut previous = 0.0_f64;
        for length in 1..=plan.len() {
            let mut best = Duration::MAX;
            for _ in 0..PASSES {
                let spent = runner.submit(&plan[..length])?;
                if spent < best {
                    best = spent;
                }
            }
            let micros = best.as_secs_f64() * 1.0e6;
            line.push_str(&format!(
                " n{length}={micros:.2}(+{:.2})",
                micros - previous
            ));
            previous = micros;
        }
        println!("packet_price kernel={name}{line}");
    }
    Ok(())
}

/// What one draw costs on the card, on rows of the two frozen vocabularies, and where the cost is.
///
/// **Prefixes of the plan, not the passes on their own.** A pass submitted alone carries the
/// standalone submission floor `row-pass-cost.md` measured at `21.06 us`; a prefix of the plan
/// carries it once, so the difference between two prefixes is what the pass between them costs
/// inside a submission. The first row of each block is that floor, taken with the same kernel over
/// a row of thirty-two.
///
/// The number to hold the whole against is `step19-sampling-cost.md`'s `2 574 us` at qwen and
/// `330 us` at bielik.
fn cost(runner: &mut DispatchRunner) -> io::Result<()> {
    const PASSES: usize = 64;
    for (name, vocabulary) in [
        ("floor-32", 32_usize),
        ("bielik-11b-Q4_K_M", 32_128),
        ("qwen38-27b-Q4_K_M", 248_320),
    ] {
        let values = model_shaped(vocabulary, 0x1234_5678_9abc_def0);
        let mut board = Board::open(runner, &values)?;
        for walk in [1_u32, 2, 8] {
            let full = sampling_plan(
                board.logits.va(),
                board.scaled.va(),
                board.state.va(),
                board.answer.va(),
                vocabulary,
                walk,
                0.7,
                0.9,
                7,
                0,
            )
            .map_err(io::Error::other)?;
            let mut previous = 0.0_f64;
            let mut line = String::new();
            for length in 1..=full.len() {
                let mut best = Duration::MAX;
                for _ in 0..PASSES {
                    board
                        .answer
                        .write(0, &[0xff_u8; SAMPLING_ANSWER_BYTES as usize])?;
                    let spent = runner.submit(&full[..length])?;
                    if spent < best {
                        best = spent;
                    }
                }
                let micros = best.as_secs_f64() * 1.0e6;
                line.push_str(&format!(
                    " p{length}={micros:.1}(+{:.1})",
                    micros - previous
                ));
                previous = micros;
            }
            board
                .answer
                .write(0, &[0xff_u8; SAMPLING_ANSWER_BYTES as usize])?;
            let mut best = Duration::MAX;
            for _ in 0..PASSES {
                let spent = runner.submit(&full)?;
                if spent < best {
                    best = spent;
                }
            }
            let mut raw = [0_u8; SAMPLING_ANSWER_BYTES as usize];
            board.answer.read(0, &mut raw)?;
            let word =
                |at: usize| u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
            println!(
                "cost model={name} vocabulary={vocabulary} walk={walk} packets={} best_us={:.2} \
                 status={} token={} candidates={} groups={}{line}",
                full.len(),
                best.as_secs_f64() * 1.0e6,
                word(8),
                word(0),
                word(4),
                word(12),
            );
        }
    }
    Ok(())
}

/// What the sampler costs **appended to a plan that is already long**, which is where it would
/// actually run.
///
/// **This is the question the standalone readings above cannot answer.** `TF-P02-038` priced a
/// packet at `2.04 us` inside a decode plan of several hundred; a four-packet submission measured
/// on its own never fills the queue, so its packets cost what a cold pipeline costs. A decode step
/// is a plan of several hundred dispatches and the sampler would be the last few of them, so the
/// honest instrument is a long plan with and without the sampler on the end.
///
/// The filler is `Program::HalfFlat` over a short row — a real shipped kernel doing real work, one
/// workgroup — repeated until the queue is as deep as a decode step's.
fn inside_a_plan(runner: &mut DispatchRunner) -> io::Result<()> {
    use tenta_backend_amd::kernels::qwen::half_arguments;
    const PASSES: usize = 32;
    const FILLER: usize = 512;
    for (name, vocabulary, walk) in [
        ("bielik-11b-Q4_K_M", 32_128_usize, 1_u32),
        ("qwen38-27b-Q4_K_M", 248_320, 2),
    ] {
        let values = model_shaped(vocabulary, 0x1234_5678_9abc_def0);
        let board = Board::open(runner, &values)?;
        let half = runner.allocate_device(4_096)?;
        let source = runner.allocate_device(8_192)?;
        let padding = || -> Vec<Dispatch> {
            (0..FILLER)
                .map(|_| Dispatch {
                    program: Program::HalfFlat,
                    barrier: true,
                    workgroups: 1,
                    arguments: half_arguments(half.va(), source.va(), 2_048),
                })
                .collect()
        };
        let filler = padding();
        let sampler = sampling_plan(
            board.logits.va(),
            board.scaled.va(),
            board.state.va(),
            board.answer.va(),
            vocabulary,
            walk,
            0.7,
            0.9,
            7,
            0,
        )
        .map_err(io::Error::other)?;
        let mut with = padding();
        with.extend(sampler);

        let best_of = |runner: &mut DispatchRunner, plan: &[Dispatch]| -> io::Result<f64> {
            let mut best = Duration::MAX;
            for _ in 0..PASSES {
                let spent = runner.submit(plan)?;
                if spent < best {
                    best = spent;
                }
            }
            Ok(best.as_secs_f64() * 1.0e6)
        };
        let without = best_of(runner, &filler)?;
        let appended = best_of(runner, &with)?;
        println!(
            "inside_a_plan model={name} vocabulary={vocabulary} walk={walk} filler={FILLER} \
             without_us={without:.2} with_us={appended:.2} sampler_us={:.2} per_packet_us={:.2}",
            appended - without,
            (appended - without) / f64::from(walk + 3),
        );
    }
    Ok(())
}

/// **The temperature is a division, and this is what says so.**
///
/// A surviving mutation is an instrument that is too weak, and one survived: replacing the exact
/// `v_div_scale_f32` / `v_div_fmas_f32` / `v_div_fixup_f32` idiom with `v_rcp_f32` and a multiply
/// moved no answer on any of the 1 116 conformance cases. It would not: the two differ by at most
/// one unit in the last place of a scaled logit, and a token only moves when a running total lands
/// within that of its own boundary. **That the difference is rarely visible in an answer is not a
/// reason to compute the wrong number** — `Logits::divide_in` divides, and a nucleus boundary is
/// decided by last bits.
///
/// So the scaled row itself is compared, bit for bit, against the host's own division over every
/// element of a row long enough to reach a reciprocal's error many times.
fn the_scaled_row_is_the_hosts_own_division(runner: &mut DispatchRunner) -> io::Result<()> {
    let length = 32_768_usize;
    let mut state = 0x51ed_2701_ba9c_e01f_u64;
    let next = |state: &mut u64| {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    };
    // Values across many exponents, because a reciprocal's error depends on the mantissa it lands
    // on and one narrow band would be one lucky sample.
    let values: Vec<f32> = (0..length)
        .map(|index| {
            let bits = next(&mut state);
            let mantissa = (bits >> 40) as f32 / 16_777_216.0;
            let scale = 2.0_f32.powi((index % 41) as i32 - 20);
            (mantissa - 0.5) * scale
        })
        .collect();
    let mut moved = 0_usize;
    let mut first = None;
    for temperature in [0.7_f32, 1.0, 2.0, 0.113, 3.9] {
        let mut board = Board::open(runner, &values)?;
        // One whole draw, which runs the pass that writes the scaled row.
        board.draw(runner, length, temperature, 0.9, 7, 0)?;
        let mut raw = vec![0_u8; length * 4];
        board.scaled.read(0, &mut raw)?;
        for (index, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
            let card = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let host = (values[index] / temperature).to_bits();
            if card != host {
                moved += 1;
                if first.is_none() {
                    first = Some(format!(
                        "t={temperature} index={index} value={} card={card:#010x} host={host:#010x}",
                        values[index]
                    ));
                }
            }
        }
    }
    println!(
        "scaled_row elements={} temperatures=5 differing={moved} first={first:?}",
        length * 5
    );
    if moved != 0 {
        return Err(io::Error::other(format!(
            "the temperature the card applies is not the division the host applies: {moved} of {} \
             elements differ, first {first:?}",
            length * 5
        )));
    }
    Ok(())
}
