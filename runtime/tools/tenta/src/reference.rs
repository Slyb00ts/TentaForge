// =============================================================================
// File: reference.rs
// Description: The reference half of a gate cell: the two frozen `llama.cpp` builds driven under
//              the same protocol as our own side, on the same card, in one recorded order.
// Example: let side = take_reference_side(&plan, Path::new("build-clean/bin/llama-bench"))?;
// =============================================================================

//! `ADR-0003` decides a cell on a ratio and names the denominator: "the reference of a cell is the
//! faster of the two frozen references (`build-clean`, `build-tuned`) measured with the same
//! protocol", on the same physical card, in the same session, with the reference side selected by
//! `-dev Vulkan1`. Until this file existed nothing in the tree could take that half, so
//! `CellRatio` had no second argument to be handed and there was no gate result at all.
//!
//! **What "the same protocol" is made to mean here, clause by clause.** Every number below is read
//! from [`MeasurementProtocol`]; this file holds no copy of any of them.
//!
//! - *One trial* is a full prefill at the context length followed by a continuation of
//!   `continuation_tokens()` tokens through the cache that prefill left. `llama-bench`'s
//!   `tg{n} @ d{ctx}` test is exactly that pair — it prefills `ctx` tokens and times the
//!   continuation — and its `pp{ctx}` test is the prefill on its own. Both phases are measured and
//!   reported separately, which is what `ADR-0003` asks for and what our own side does off one
//!   pass.
//! - *The warm-up* is `minimum_declared_warmup()` repetitions, declared in advance and before the
//!   clock. It is declared by asking for `warm-up + counted` repetitions and taking the last
//!   `counted`, decided before the run and independently of what any of them produced. The warm-up
//!   values are dropped where they are read and are stored nowhere.
//! - *The counted trials* are `counted_trials()`, all of them, in order. Nothing is discarded after
//!   its value is known.
//! - *The statistics* are recomputed here from the per-repetition `samples_ns` the instrument
//!   reports, never parsed out of its `avg ± stddev` summary and never taken from its rounded
//!   `samples_ts`. The mean, the sample deviation, the Student interval and the coefficient of
//!   variation are `tenta-telemetry`'s, the same code that reduces our own side.
//! - *The card* is not asserted. The draw of every AMD card on this host is sampled while the
//!   reference runs, and the cell is refused unless the gate card is the one that took the load.
//!   A caller free to name the card is a caller free to name one that never ran the work.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tenta_serving::{FrozenReferenceBinary, MeasurementProtocol, MetricKind};

/// How often the parent samples the boards while the reference runs.
const DRAW_SAMPLE_INTERVAL: Duration = Duration::from_millis(400);

/// The draw, in milliwatts, below which a board was not the board that did the work.
///
/// Measured rather than guessed: the gate card idles at `10`–`11 W`, its neighbour at `33`–`35 W`,
/// and either pins its `299 W` cap within sixteen seconds of taking a decode load
/// (`evidence/TF-P02-029/`, `ADR-0003` P1). A hundred watts is far above both idle bands and far
/// below what any real run reaches.
const LOADED_DRAW_MILLIWATTS: u64 = 100_000;

/// How far apart two boards' peaks have to be before one of them can be called the one that ran.
const LOAD_MARGIN_MILLIWATTS: u64 = 50_000;

/// One phase of one reference build: the counted per-trial rates, in the order they were taken.
pub struct ReferencePhase {
    pub metric: MetricKind,
    pub counted: Vec<f64>,
}

/// Both phases of one frozen build, and the identity of the binary that produced them.
pub struct ReferenceSide {
    pub binary: FrozenReferenceBinary,
    pub decode: ReferencePhase,
    pub prompt: ReferencePhase,
}

/// Everything the reference side needs that is not the protocol's.
pub struct ReferencePlan<'a> {
    pub model: &'a Path,
    pub context: usize,
    /// The `-dev` selector of the gate card on the reference side, as `ADR-0003` writes it.
    pub device: &'a str,
    /// The PCI address of the gate card, whose draw has to be the one that rises.
    pub gate_card_bdf: &'a str,
}

/// Takes both phases of one frozen build, refusing anything it cannot substantiate.
pub fn take_reference_side(
    plan: &ReferencePlan<'_>,
    binary_path: &Path,
    protocol: &MeasurementProtocol,
) -> io::Result<ReferenceSide> {
    let binary = FrozenReferenceBinary::of_file(binary_path)?.map_err(|error| {
        io::Error::other(format!(
            "{} is not a frozen reference of ADR-0003: {error}",
            binary_path.display()
        ))
    })?;
    let repetitions = protocol
        .minimum_declared_warmup()
        .saturating_add(protocol.counted_trials());
    println!(
        "tenta gate-reference build={} sha256={} binary={} repetitions={repetitions} \
         warmup={} counted={} continuation_tokens={} context={} device={} gate_card={}",
        binary.build(),
        binary.digest_hex(),
        binary_path.display(),
        protocol.minimum_declared_warmup(),
        protocol.counted_trials(),
        protocol.continuation_tokens(),
        plan.context,
        plan.device,
        plan.gate_card_bdf,
    );

    // The order of the two invocations is part of the record: `ADR-0003` P2 makes the sweep order
    // part of the protocol, and a phase taken in another order is not the same phase.
    let prompt = run_phase(
        plan,
        binary_path,
        protocol,
        Phase::Prompt,
        repetitions,
        binary.build().as_str(),
    )?;
    let decode = run_phase(
        plan,
        binary_path,
        protocol,
        Phase::Decode,
        repetitions,
        binary.build().as_str(),
    )?;
    Ok(ReferenceSide {
        binary,
        decode,
        prompt,
    })
}

/// Which of the two phases of a trial an invocation measures.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// The prefill at the context length, from an empty cache. `pp{ctx}`.
    Prompt,
    /// The continuation of `continuation_tokens()` tokens through the cache a prefill of `ctx`
    /// tokens left. `tg{n} @ d{ctx}`.
    Decode,
}

impl Phase {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Prompt => "prompt",
            Self::Decode => "decode",
        }
    }

    const fn metric(self) -> MetricKind {
        match self {
            Self::Prompt => MetricKind::PromptTokensPerSecond,
            Self::Decode => MetricKind::DecodeTokensPerSecond,
        }
    }
}

/// Runs one invocation of the frozen build and reduces it to the counted per-trial rates.
fn run_phase(
    plan: &ReferencePlan<'_>,
    binary_path: &Path,
    protocol: &MeasurementProtocol,
    phase: Phase,
    repetitions: u32,
    build: &str,
) -> io::Result<ReferencePhase> {
    let continuation = protocol.continuation_tokens().to_string();
    let context = plan.context.to_string();
    let repeat = repetitions.to_string();
    let arguments: Vec<&str> = match phase {
        Phase::Prompt => vec![
            "-m",
            "",
            "-dev",
            plan.device,
            "-p",
            &context,
            "-n",
            "0",
            "-r",
            &repeat,
            "-o",
            "json",
        ],
        Phase::Decode => vec![
            "-m",
            "",
            "-dev",
            plan.device,
            "-p",
            "0",
            "-n",
            &continuation,
            "-d",
            &context,
            "-r",
            &repeat,
            "-o",
            "json",
        ],
    };
    let mut command = Command::new(binary_path);
    for (index, argument) in arguments.iter().enumerate() {
        if index == 1 {
            command.arg(plan.model);
        } else {
            command.arg(argument);
        }
    }
    let stdout_path = scratch_path(build, phase, "json");
    let stderr_path = scratch_path(build, phase, "err");
    command
        .stdout(Stdio::from(fs::File::create(&stdout_path)?))
        .stderr(Stdio::from(fs::File::create(&stderr_path)?));
    println!(
        "tenta gate-reference build={build} phase={} invocation={:?}",
        phase.as_str(),
        command
    );

    let boards = amd_boards()?;
    let opened = draw_of(&boards);
    let mut child = command.spawn()?;
    let mut peak = opened.clone();
    let started = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            if !status.success() {
                let stderr = fs::read_to_string(&stderr_path).unwrap_or_default();
                return Err(io::Error::other(format!(
                    "{} exited {status} on the {} phase; stderr tail: {}",
                    binary_path.display(),
                    phase.as_str(),
                    stderr.lines().rev().take(4).collect::<Vec<_>>().join(" | ")
                )));
            }
            break;
        }
        std::thread::sleep(DRAW_SAMPLE_INTERVAL);
        for (index, reading) in draw_of(&boards).into_iter().enumerate() {
            if let (Some(slot), Some(sample)) = (peak.get_mut(index), reading) {
                *slot = Some(slot.unwrap_or(0).max(sample));
            }
        }
    }
    let elapsed = started.elapsed();

    attest_the_card_that_did_the_work(&boards, &opened, &peak, plan.gate_card_bdf, phase)?;

    let json = fs::read_to_string(&stdout_path)?;
    let counted = counted_rates(&json, plan, protocol, phase)?;
    println!(
        "tenta gate-reference build={build} phase={} wall_s={:.1} counted={} \
         first={:.3} last={:.3}",
        phase.as_str(),
        elapsed.as_secs_f64(),
        counted.len(),
        counted.first().copied().unwrap_or(f64::NAN),
        counted.last().copied().unwrap_or(f64::NAN),
    );
    Ok(ReferencePhase {
        metric: phase.metric(),
        counted,
    })
}

/// Where this run parks one invocation's output. Named by build and phase so a raw file can be
/// kept beside the evidence rather than reconstructed.
fn scratch_path(build: &str, phase: Phase, extension: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "tenta-gate-reference-{build}-{}.{extension}",
        phase.as_str()
    ))
}

/// The AMD cards of this host, as `(bdf, hwmon directory)`.
///
/// Enumerated rather than assumed: the reference side is selected by a Vulkan index and the gate
/// card is named by a PCI address, and nothing connects the two except which card takes the load.
fn amd_boards() -> io::Result<Vec<(String, PathBuf)>> {
    let mut boards = Vec::new();
    for entry in fs::read_dir("/sys/class/hwmon")? {
        let directory = entry?.path();
        let name = fs::read_to_string(directory.join("name")).unwrap_or_default();
        if name.trim() != "amdgpu" {
            continue;
        }
        let Ok(device) = fs::canonicalize(directory.join("device")) else {
            continue;
        };
        let Some(bdf) = device.file_name().and_then(|raw| raw.to_str()) else {
            continue;
        };
        boards.push((bdf.to_owned(), directory));
    }
    boards.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(boards)
}

/// The average draw of every board, in milliwatts, or `None` where the board would not answer.
fn draw_of(boards: &[(String, PathBuf)]) -> Vec<Option<u64>> {
    boards
        .iter()
        .map(|(_, directory)| {
            fs::read_to_string(directory.join("power1_average"))
                .ok()
                .and_then(|raw| raw.trim().parse::<u64>().ok())
                .map(|microwatts| microwatts / 1_000)
        })
        .collect()
}

/// Refuses the phase unless the gate card is the board that carried the load.
///
/// This is the reference side's device attestation and it is a measurement, not a parameter. The
/// candidate side reads its card off what the answers attested; the reference side is an external
/// process that reports a Vulkan index and no PCI address, so the only honest link between
/// `-dev Vulkan1` and `0000:07:00.0` is which silicon did the work.
///
/// **It reads the peak draw, not the rise from the sample before the phase started, and the
/// difference is not cosmetic.** The first version of this check compared each board's peak with
/// its own baseline, and refused the fourth phase of the first real run: the board was already at
/// `252 W` from the phase that had just ended, so a decode phase that pinned the `299 W` cap
/// "rose" only `47 mW`-thousand and read as idle. The physical fact that identifies the card is
/// **being at its cap**, not having got there during this particular window, and the model now
/// says that. The baseline is still read and still printed, because it is what makes the peak
/// legible; it is no longer what the refusal turns on. No threshold of `ADR-0003` is involved
/// here in either version: this bound is a property of these boards, not of the gate.
fn attest_the_card_that_did_the_work(
    boards: &[(String, PathBuf)],
    opened: &[Option<u64>],
    peak: &[Option<u64>],
    gate_card_bdf: &str,
    phase: Phase,
) -> io::Result<()> {
    let rendered = boards
        .iter()
        .enumerate()
        .map(|(index, (bdf, _))| {
            let base = opened.get(index).copied().flatten();
            let top = peak.get(index).copied().flatten();
            format!(
                "{bdf}=[{}->{}]mW",
                base.map_or_else(|| "unreadable".to_owned(), |value| value.to_string()),
                top.map_or_else(|| "unreadable".to_owned(), |value| value.to_string()),
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    println!(
        "tenta gate-reference phase={} draw {rendered}",
        phase.as_str()
    );
    let peaks: Vec<(String, Option<u64>)> = boards
        .iter()
        .enumerate()
        .map(|(index, (bdf, _))| (bdf.clone(), peak.get(index).copied().flatten()))
        .collect();
    let Some(Some(gate_peak)) = peaks
        .iter()
        .find(|(bdf, _)| bdf == gate_card_bdf)
        .map(|(_, top)| *top)
    else {
        return Err(io::Error::other(format!(
            "the gate card {gate_card_bdf} exposes no draw on this host, so nothing can say which \
             card ran the reference; a cell that cannot name its card is not a cell"
        )));
    };
    if gate_peak < LOADED_DRAW_MILLIWATTS {
        return Err(io::Error::other(format!(
            "the gate card {gate_card_bdf} never went above {gate_peak} mW while the reference \
             ran, which is below the {LOADED_DRAW_MILLIWATTS} mW a loaded board of this machine \
             sits at; the work went somewhere else"
        )));
    }
    // And no other board of the host may have been carrying it instead of, or alongside, the gate
    // card: two identical R9700 sit in this machine and a Vulkan index names neither of them.
    if let Some((other, Some(other_peak))) = peaks
        .iter()
        .filter(|(bdf, _)| bdf != gate_card_bdf)
        .max_by_key(|(_, top)| top.unwrap_or(0))
        && other_peak.saturating_add(LOAD_MARGIN_MILLIWATTS) > gate_peak
    {
        return Err(io::Error::other(format!(
            "{other} peaked at {other_peak} mW against the gate card's {gate_peak} mW, which is \
             not far enough apart to say the reference ran on {gate_card_bdf} alone"
        )));
    }
    Ok(())
}

/// The counted per-trial rates of one phase, recomputed from the instrument's raw samples.
///
/// Every refusal here is fail-closed and names what it checked, because a reference cell built out
/// of a misread test entry is worse than no reference cell: it would divide cleanly and mean
/// nothing.
fn counted_rates(
    json: &str,
    plan: &ReferencePlan<'_>,
    protocol: &MeasurementProtocol,
    phase: Phase,
) -> io::Result<Vec<f64>> {
    let objects = top_level_objects(json);
    if objects.len() != 1 {
        return Err(io::Error::other(format!(
            "the {} phase asked the reference for one test and it reported {}; a cell is not built \
             out of a report nobody can attribute",
            phase.as_str(),
            objects.len()
        )));
    }
    let object = objects.first().map(String::as_str).unwrap_or_default();
    let integer = |key: &str| -> io::Result<i64> {
        field(object, key)
            .and_then(|raw| raw.trim().parse::<i64>().ok())
            .ok_or_else(|| {
                io::Error::other(format!(
                    "the reference's report carries no readable `{key}` for the {} phase",
                    phase.as_str()
                ))
            })
    };
    let context = i64::try_from(plan.context).unwrap_or(i64::MAX);
    let continuation = i64::from(protocol.continuation_tokens());
    // What the instrument says it ran, checked against what it was asked to run. `-p`/`-n`/`-d`
    // are the three numbers that define the trial, and a silent default on any of them would make
    // the cell measure something other than its own name.
    let (expected_prompt, expected_gen, expected_depth) = match phase {
        Phase::Prompt => (context, 0, 0),
        Phase::Decode => (0, continuation, context),
    };
    for (key, expected) in [
        ("n_prompt", expected_prompt),
        ("n_gen", expected_gen),
        ("n_depth", expected_depth),
    ] {
        let found = integer(key)?;
        if found != expected {
            return Err(io::Error::other(format!(
                "the reference ran `{key}={found}` where the {} phase of this cell is `{expected}`",
                phase.as_str()
            )));
        }
    }
    let devices = text_field(object, "devices").unwrap_or_default();
    if devices != plan.device {
        return Err(io::Error::other(format!(
            "the reference reports `devices={devices}` and this cell is being taken on \
             `{}`",
            plan.device
        )));
    }
    let model = text_field(object, "model_filename").unwrap_or_default();
    if Path::new(&model) != plan.model {
        return Err(io::Error::other(format!(
            "the reference loaded `{model}` and this cell is `{}`",
            plan.model.display()
        )));
    }

    let samples = number_array(object, "samples_ns").ok_or_else(|| {
        io::Error::other(format!(
            "the reference's report carries no `samples_ns` for the {} phase, so the statistics \
             would have to be read out of its own summary line",
            phase.as_str()
        ))
    })?;
    let warmup = usize::try_from(protocol.minimum_declared_warmup()).unwrap_or(usize::MAX);
    let counted = usize::try_from(protocol.counted_trials()).unwrap_or(usize::MAX);
    if samples.len() != warmup.saturating_add(counted) {
        return Err(io::Error::other(format!(
            "the reference reported {} repetitions of the {} phase where the profile declares {} \
             warm-up and {counted} counted",
            samples.len(),
            phase.as_str(),
            warmup
        )));
    }
    // The declared warm-up, dropped where it is read. Its values are not returned, not printed and
    // not stored: a warm-up whose numbers survive could be consulted after the fact.
    let tokens = match phase {
        Phase::Prompt => plan.context as f64,
        Phase::Decode => f64::from(protocol.continuation_tokens()),
    };
    let mut rates = Vec::with_capacity(counted);
    for (index, nanoseconds) in samples.iter().enumerate().skip(warmup) {
        if *nanoseconds <= 0.0 || !nanoseconds.is_finite() {
            return Err(io::Error::other(format!(
                "repetition {index} of the {} phase reported {nanoseconds} ns",
                phase.as_str()
            )));
        }
        let rate = tokens / (nanoseconds / 1.0e9);
        println!(
            "tenta gate-reference phase={} pass={index} counted=true tokens_per_second={rate:.3}",
            phase.as_str()
        );
        rates.push(rate);
    }
    Ok(rates)
}

// ---- the smallest reader of the instrument's report that can refuse ---------------------------

/// The top-level objects of a JSON array, split on brace depth outside strings.
fn top_level_objects(json: &str) -> Vec<String> {
    let mut objects = Vec::new();
    let mut depth = 0usize;
    let mut current = String::new();
    let mut in_string = false;
    let mut escaped = false;
    for character in json.chars() {
        if in_string {
            current.push(character);
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_string = false;
            }
            continue;
        }
        match character {
            '"' => {
                in_string = true;
                if depth > 0 {
                    current.push(character);
                }
            }
            '{' => {
                depth += 1;
                if depth == 1 {
                    current.clear();
                } else {
                    current.push(character);
                }
            }
            '}' => {
                if depth == 1 {
                    objects.push(std::mem::take(&mut current));
                } else if depth > 1 {
                    current.push(character);
                }
                depth = depth.saturating_sub(1);
            }
            _ => {
                if depth > 0 {
                    current.push(character);
                }
            }
        }
    }
    objects
}

/// The raw text of one field of one object, at the object's own depth.
fn field<'a>(object: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":");
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let bytes = object.as_bytes();
    let mut index = 0usize;
    while index < bytes.len() {
        let character = *bytes.get(index)?;
        if in_string {
            if escaped {
                escaped = false;
            } else if character == b'\\' {
                escaped = true;
            } else if character == b'"' {
                in_string = false;
            }
            index += 1;
            continue;
        }
        match character {
            b'"' => {
                if depth == 0 && object.get(index..)?.starts_with(&needle) {
                    let value_start = index + needle.len();
                    return Some(value_end(object.get(value_start..)?));
                }
                in_string = true;
            }
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
        index += 1;
    }
    None
}

/// The text of one value, up to the comma that ends it at its own depth.
fn value_end(rest: &str) -> &str {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, character) in rest.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_string = false;
            }
            continue;
        }
        match character {
            '"' => in_string = true,
            '{' | '[' => depth += 1,
            '}' | ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => return rest.get(..offset).unwrap_or(rest),
            _ => {}
        }
    }
    rest
}

/// A string field, unquoted.
fn text_field(object: &str, key: &str) -> Option<String> {
    let raw = field(object, key)?.trim();
    let inner = raw.strip_prefix('"')?.strip_suffix('"')?;
    Some(inner.to_owned())
}

/// An array of numbers.
fn number_array(object: &str, key: &str) -> Option<Vec<f64>> {
    let raw = field(object, key)?.trim();
    let inner = raw.strip_prefix('[')?.strip_suffix(']')?;
    let mut values = Vec::new();
    for piece in inner.split(',') {
        let piece = piece.trim();
        if piece.is_empty() {
            continue;
        }
        values.push(piece.parse::<f64>().ok()?);
    }
    Some(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test entry of the instrument's own report, trimmed to the fields this file reads.
    const ONE_ENTRY: &str = r#"[
  {
    "build_commit": "2f56fc3",
    "model_filename": "/srv/models/bielik-7b-Q4_K_M.gguf",
    "devices": "Vulkan1",
    "n_prompt": 0,
    "n_gen": 256,
    "n_depth": 512,
    "avg_ns": 2400000000,
    "stddev_ns": 1000000,
    "samples_ns": [ 2400000000, 2410000000 ],
    "samples_ts": [ 106.667, 106.224 ]
  }
]"#;

    /// The statistics are recomputed from the raw per-repetition samples, never read off the
    /// instrument's own summary.
    ///
    /// `avg_ns` and `stddev_ns` are in the report and are deliberately not consulted: the
    /// instrument reduces over its own repetitions with its own rule, and `ADR-0003` fixes ours.
    #[test]
    fn the_reference_rates_come_from_the_per_repetition_samples() {
        let objects = top_level_objects(ONE_ENTRY);
        assert_eq!(objects.len(), 1);
        let object = objects.first().expect("one entry");
        assert_eq!(field(object, "n_gen").map(str::trim), Some("256"));
        assert_eq!(text_field(object, "devices").as_deref(), Some("Vulkan1"));
        let samples = number_array(object, "samples_ns").expect("the raw samples");
        assert_eq!(samples, vec![2_400_000_000.0, 2_410_000_000.0]);
        // 256 tokens over 2.4 s and over 2.41 s, computed here rather than read off `samples_ts`,
        // whose three decimals would lose the fourth digit the citation prints.
        let first = 256.0 / (samples[0] / 1.0e9);
        assert!((first - 106.6666666).abs() < 1.0e-6, "{first}");
    }

    /// A report whose test is not the test this cell asked for is refused, not divided.
    #[test]
    fn a_reference_report_of_another_test_is_refused() {
        // The file the entry names: nothing opens it, the report's name is compared with it.
        let model = PathBuf::from("/srv/models/bielik-7b-Q4_K_M.gguf");
        let plan = ReferencePlan {
            model: &model,
            context: 512,
            device: "Vulkan1",
            gate_card_bdf: "0000:07:00.0",
        };
        let protocol = MeasurementProtocol::PARITY_GATE_WARM_SENSORS;
        // The entry above is the decode phase and says so; asked for the prompt phase, it refuses.
        let refusal = counted_rates(ONE_ENTRY, &plan, &protocol, Phase::Prompt)
            .expect_err("a decode entry is not a prompt phase");
        assert!(refusal.to_string().contains("n_prompt=0"), "{refusal}");
        // And the same entry on the right phase refuses for the count, because two repetitions are
        // not the profile's warm-up plus its counted trials.
        let refusal = counted_rates(ONE_ENTRY, &plan, &protocol, Phase::Decode)
            .expect_err("two repetitions are not a cell");
        assert!(refusal.to_string().contains("2 repetitions"), "{refusal}");
    }

    /// The card that did the work is the card the cell is accounted against.
    ///
    /// The three shapes that matter, and the fourth one is the regression this check was rewritten
    /// for: a board already loaded when the phase opens is still the board that did the work.
    #[test]
    fn a_reference_run_on_the_other_card_is_refused() {
        let boards = vec![
            ("0000:03:00.0".to_owned(), PathBuf::from("/dev/null")),
            ("0000:07:00.0".to_owned(), PathBuf::from("/dev/null")),
        ];
        let idle = vec![Some(35_000), Some(11_000)];
        // The other card took the load and the gate card stayed idle.
        let wrong = vec![Some(299_000), Some(12_000)];
        let refusal = attest_the_card_that_did_the_work(
            &boards,
            &idle,
            &wrong,
            "0000:07:00.0",
            Phase::Decode,
        )
        .expect_err("the work went to the other card");
        assert!(refusal.to_string().contains("below the"), "{refusal}");

        // Both boards at their cap, which a `-dev` naming two devices would produce: not far
        // enough apart to say the reference ran on the gate card alone.
        let both = vec![Some(299_000), Some(299_000)];
        let refusal =
            attest_the_card_that_did_the_work(&boards, &idle, &both, "0000:07:00.0", Phase::Decode)
                .expect_err("two loaded boards name neither");
        assert!(
            refusal.to_string().contains("not far enough apart"),
            "{refusal}"
        );

        // Nothing took any load at all, which is the shape a misdirected `-dev` produces.
        let quiet = vec![Some(36_000), Some(12_000)];
        let refusal = attest_the_card_that_did_the_work(
            &boards,
            &idle,
            &quiet,
            "0000:07:00.0",
            Phase::Decode,
        )
        .expect_err("no card did the work");
        assert!(refusal.to_string().contains("below the"), "{refusal}");

        // And the gate card carrying the load is admitted.
        let right = vec![Some(36_000), Some(299_000)];
        assert!(
            attest_the_card_that_did_the_work(
                &boards,
                &idle,
                &right,
                "0000:07:00.0",
                Phase::Decode
            )
            .is_ok()
        );

        // The regression: the phase before this one left the board at `252 W`, so its draw *rose*
        // by only `47 W` while it sat at its cap for the whole of this phase. A check that reads
        // the rise refuses this, and refusing it is wrong — the board was doing the work the
        // entire time.
        let already_hot = vec![Some(35_000), Some(252_000)];
        let still_working = vec![Some(36_000), Some(299_000)];
        assert!(
            attest_the_card_that_did_the_work(
                &boards,
                &already_hot,
                &still_working,
                "0000:07:00.0",
                Phase::Decode
            )
            .is_ok(),
            "a board already at load when the phase opened is still the board that ran it"
        );
    }

    /// This file holds no copy of any number of the protocol.
    ///
    /// The same rule `the_gate_cli_holds_no_second_copy_of_this_protocol` keeps over `main.rs`:
    /// the warm-up, the counted trials and the continuation length are read from
    /// `MeasurementProtocol` and are nowhere else in this source.
    #[test]
    fn the_reference_road_holds_no_second_copy_of_the_protocol() {
        let source = include_str!("reference.rs");
        let body = source
            .split_once("#[cfg(test)]")
            .map(|(before, _)| before)
            .expect("this file has a test module");
        for literal in ["20", "10", "256", "0.03"] {
            assert!(
                !body.contains(&format!("= {literal};")),
                "the reference road writes down `{literal}`, which belongs to MeasurementProtocol"
            );
        }
        assert!(body.contains("protocol.minimum_declared_warmup()"));
        assert!(body.contains("protocol.counted_trials()"));
        assert!(body.contains("protocol.continuation_tokens()"));
    }
}
