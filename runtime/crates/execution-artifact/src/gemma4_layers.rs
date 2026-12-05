// =============================================================================
// File: gemma4_layers.rs
// Description: Gemma 4's residual stream layer by layer (`--diagnostics gemma4-layers=<dir>`): the CPU's, the Apple
//              GPU's and AMD's engines write the rows a pass reads after every layer's attention sum, feed-forward and output, and a
//              run given another run's directory (`gemma4-layers-against=<dir>`) prints each layer's distance from it.
//              Diagnostic only: no instrument changes an answer.
// Example: tenta run --backend apple-gpu --diagnostics gemma4-layers=/x/device,gemma4-layers-against=/x/oracle ...
// =============================================================================

//! **Where a device leaves the oracle, layer by layer** (the coordinator's ruling of 2026-12-05: the 31B's logits on
//! the Apple GPU stood at 2.24 times the oracle's drift against AMD's 1.10, and nothing before the logits said which
//! layer). A Gemma 4 engine that runs with [`enable`] writes, for every pass that answers logits, the rows it answers
//! (each run's last) after each layer's two stages:
//!
//! - **`attention`**: `h + rms(o)·w_post_attention`, the residual after the attention's sum;
//! - **`feed_forward`**: the feed-forward's down product `D·(gelu(G·x) ⊙ U·x)`, before its norm;
//! - **`output`**: the layer's output, after the feed-forward, any per-layer input and the layer's scale.
//!
//! A pass is one file, `<dir>/<engine>-pass<k>-l<layers>-r<runs>-h<hidden>.f32`: little-endian `f32`, layer-major,
//! then the stage, then the run, then the hidden width; `k` counts the process's passes that answer logits from zero,
//! so a run of one request numbers its prompt `0` and its decode steps after it on every engine. A run given another
//! directory ([`enable`]'s `against`) reads that directory's pass of the same `k` and figures and prints one line a
//! layer and run, each stage's largest difference relative to the other run's largest magnitude:
//! `gemma4-layers pass=<k> run=<r> layer=<l> attention=<rel> feed_forward=<rel> output=<rel>`.
//!
//! **Held only where both runs cut the same passes**: a run of one request whose prompt is one pass on each engine
//! (`tenta run`, a prompt within one pass). The CPU writes the runs a wave answers and the Apple GPU every run of its
//! pass, so a pass of several requests or a prompt cut into several passes numbers its files differently on each, and
//! the comparison says it found no pass or holds two different passes against each other. The drift of the oracle itself is the
//! engine test's (`gemma4_oracle::model_logits_drawn`), not printed here.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// The stages of a layer written: the attention's sum, the feed-forward's down product, the layer's output.
pub const STAGES: usize = 3;

/// Where [`enable`] writes, and the directory a run is held against.
static PLACES: Mutex<Option<(PathBuf, Option<PathBuf>)>> = Mutex::new(None);

/// The passes written so far.
static PASSES: AtomicU64 = AtomicU64::new(0);

/// **Turns the instrument on** (`--diagnostics gemma4-layers=<dir>`, and `gemma4-layers-against=<dir>`): every Gemma 4
/// pass that answers logits writes its rows into `dir`, and where `against` is given prints its distance from that
/// directory's pass of the same number.
pub fn enable(dir: PathBuf, against: Option<PathBuf>) {
    if let Ok(mut places) = PLACES.lock() {
        *places = Some((dir, against));
    }
}

/// Whether [`enable`] was asked: read once a pass.
#[must_use]
pub fn on() -> bool {
    PLACES.lock().is_ok_and(|places| places.is_some())
}

/// The name of a pass's file.
fn file_name(engine: &str, pass: u64, (layers, runs, hidden): (usize, usize, usize)) -> String {
    format!("{engine}-pass{pass}-l{layers}-r{runs}-h{hidden}.f32")
}

/// **Writes one pass's rows** (`values`: `[layers][STAGES][runs][hidden]`, the stages in [`STAGES`]' order) under `engine`'s name and, where a run is
/// held against another directory, prints each layer's distance from it. A file that cannot be written or read is
/// said on stderr; the pass goes on.
pub fn record(engine: &str, (layers, runs, hidden): (usize, usize, usize), values: &[f32]) {
    let Some((dir, against)) = PLACES.lock().ok().and_then(|places| places.clone()) else {
        return;
    };
    let pass = PASSES.fetch_add(1, Ordering::Relaxed);
    let figures = (layers, runs, hidden);
    if values.len() != layers * STAGES * runs * hidden {
        eprintln!(
            "gemma4-layers pass={pass}: {} values for {layers} layers, {runs} runs of {hidden}",
            values.len()
        );
        return;
    }
    // written beside its name and renamed, so a run held against this directory never reads a pass half written
    let path = dir.join(file_name(engine, pass, figures));
    let partial = dir.join(format!(".{}.partial", file_name(engine, pass, figures)));
    let written = std::fs::create_dir_all(&dir).and_then(|()| {
        let mut file = std::io::BufWriter::new(std::fs::File::create(&partial)?);
        for value in values {
            file.write_all(&value.to_le_bytes())?;
        }
        file.flush()?;
        drop(file);
        std::fs::rename(&partial, &path)
    });
    if let Err(error) = written {
        eprintln!("gemma4-layers: {}: {error}", path.display());
    }
    if let Some(against) = against {
        match held_against(&against, engine, pass, figures) {
            Ok(Some(other)) => print_distances(pass, figures, values, &other),
            Ok(None) => eprintln!(
                "gemma4-layers pass={pass}: no pass {pass} of {layers} layers, {runs} runs of {hidden} in {}",
                against.display()
            ),
            Err(error) => eprintln!("gemma4-layers: {}: {error}", against.display()),
        }
    }
}

/// The other run's pass of the same number and figures (any engine's but `engine`'s own), its values.
fn held_against(
    dir: &Path,
    engine: &str,
    pass: u64,
    figures: (usize, usize, usize),
) -> std::io::Result<Option<Vec<f32>>> {
    let suffix = file_name("", pass, figures);
    for entry in std::fs::read_dir(dir)? {
        let name = entry?.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(other) = name.strip_suffix(suffix.as_str()) else {
            continue;
        };
        if other.is_empty() || other == engine || other.contains("-pass") {
            continue;
        }
        let bytes = std::fs::read(dir.join(name))?;
        let (words, rest) = bytes.as_chunks::<4>();
        let (layers, runs, hidden) = figures;
        if !rest.is_empty() || words.len() != layers * STAGES * runs * hidden {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{name}: {} bytes, not the pass's figures", bytes.len()),
            ));
        }
        return Ok(Some(
            words.iter().map(|word| f32::from_le_bytes(*word)).collect(),
        ));
    }
    Ok(None)
}

/// **The largest difference of `got` from `want` relative to `want`'s largest magnitude** (the engine tests' measure
/// of a logits row); zero for an empty or all-zero `want`.
#[must_use]
pub fn relative(got: &[f32], want: &[f32]) -> f64 {
    let largest = want
        .iter()
        .fold(0.0_f64, |most, value| most.max(f64::from(value.abs())));
    if largest == 0.0 {
        return 0.0;
    }
    got.iter().zip(want).fold(0.0_f64, |most, (got, want)| {
        most.max((f64::from(*got) - f64::from(*want)).abs())
    }) / largest
}

/// One line a layer and run: each stage's [`relative`] distance.
fn print_distances(
    pass: u64,
    (layers, runs, hidden): (usize, usize, usize),
    got: &[f32],
    want: &[f32],
) {
    for layer in 0..layers {
        for run in 0..runs {
            let at = |stage: usize| ((layer * STAGES + stage) * runs + run) * hidden;
            let stage = |index: usize| {
                let range = at(index)..at(index) + hidden;
                match (got.get(range.clone()), want.get(range)) {
                    (Some(got), Some(want)) => relative(got, want),
                    _ => f64::NAN,
                }
            };
            eprintln!(
                "gemma4-layers pass={pass} run={run} layer={layer} attention={:.3e} feed_forward={:.3e} output={:.3e}",
                stage(0),
                stage(1),
                stage(2)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{file_name, held_against, relative};

    /// **A pass is held against the other engine's pass of the same number and figures, never its own or another
    /// pass's**, and the distance is the largest difference relative to the other's largest magnitude.
    ///
    /// **Mutation.** Read the engine's own file, or match a pass by its prefix (pass 1 against pass 10): this fails.
    #[test]
    fn a_pass_is_held_against_the_other_engines_pass_of_its_number() {
        let dir = std::env::temp_dir().join(format!("gemma4-layers-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a directory");
        let write = |engine: &str, pass: u64, value: f32| {
            let bytes: Vec<u8> = [value; 6].iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(dir.join(file_name(engine, pass, (1, 1, 2))), bytes).expect("written");
        };
        write("cpu", 1, 1.0);
        write("cpu", 10, 9.0);
        write("apple-gpu", 1, 5.0);
        let other = held_against(&dir, "apple-gpu", 1, (1, 1, 2))
            .expect("read")
            .expect("the CPU's pass 1");
        assert_eq!(other, vec![1.0; 6]);
        assert!(
            held_against(&dir, "apple-gpu", 2, (1, 1, 2))
                .expect("read")
                .is_none()
        );
        assert!(
            held_against(&dir, "apple-gpu", 1, (1, 2, 2))
                .expect("read")
                .is_none()
        );
        // a file of the pass's name and another length is refused, never read short
        std::fs::write(dir.join(file_name("cpu", 3, (1, 1, 2))), [0_u8; 8]).expect("written");
        assert!(held_against(&dir, "apple-gpu", 3, (1, 1, 2)).is_err());
        std::fs::remove_dir_all(&dir).expect("removed");
        assert!((relative(&[1.0, 2.5], &[1.0, 2.0]) - 0.25).abs() < 1e-12);
        assert!(relative(&[1.0], &[0.0]).abs() < f64::EPSILON);
    }
}
