// =============================================================================
// File: feature_dump.rs
// Description: `--diagnostics dump-features=<dir>`: the target's residual features at the DSpine
//              drafter's target layers, recorded from the hybrid engine's own serving passes and
//              written as they run in the dump format the CPU DSpine oracle reads.
// Example: let mut dump = FeatureDump::new(dir, DSPINE_TARGET_LAYERS.to_vec(), 5120);
// =============================================================================

//! A diagnostic (TF-P02-104, slice A1 of `evidence/TF-P02-104/apple-dspine-port-design-20261109.md`):
//! no serving figure comes from it and nothing reads it back.
//!
//! **What is recorded.** Every pass of a seat the hybrid engine runs — prompt chunks, decode steps
//! and the kept rows of a committed verify — copies the residual after each layer in
//! [`DSPINE_TARGET_LAYERS`] (zero-based: the output of that layer, the rows the DFlash capture
//! copies) into the pass's capture buffer, in `f32`; this recorder writes those rows, the tokens fed
//! and the target's greedy pick after the last one. A seat's record starts at a pass from position
//! zero and follows it while every pass continues where the last one stopped; a seat that moved any
//! other way (a prefix attached, a pass that failed, a replay that could not be rebuilt) is forgotten
//! until it starts again at zero.
//!
//! **The prompt** is every position fed before the seat's first decode step or verify (prompt chunks
//! are the prefill words; a request that never decoded is all prompt).
//!
//! **What is written**, into the first free `<dir>/<n>` (`n` from 1) claimed when a seat starts at
//! zero, as `backends/amd/examples/dspine-features.rs` writes it: `features.f32`, little-endian,
//! `positions × target layers × hidden` (each position's layers side by side, in
//! [`DSPINE_TARGET_LAYERS`] order); `tokens.u32`, every token fed then the target's last pick (one
//! token more than the positions); `meta.txt`, the counts (`prompt_tokens=` is the line the oracle
//! reads). **The three files agree after every recorded pass**: the features are appended and the
//! two small files rewritten each time, because the engine never learns when a request ends (an idle
//! seat stays seated for the prefix cache, and a one-shot `tenta run` exits without giving it back),
//! so the dump is whole whenever the process stops. A verify's rows wait in memory for their commit.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// **The DSpine b16 drafter's target layers** (`target_layer_ids` of
/// `tencent/Qwen3.8-27B-DSpine-b16`'s config): the residuals the dump captures, in this order.
pub(crate) const DSPINE_TARGET_LAYERS: [usize; 5] = [1, 16, 31, 46, 61];

/// A verify pass's rows of one seat, kept until the host commits a prefix of them.
#[derive(Debug)]
struct Pending {
    tokens: Vec<u32>,
    features: Vec<f32>,
    /// The target's pick after each row (`None` for a row that held no number).
    picks: Vec<Option<u32>>,
}

/// One seat's record, open on its directory.
#[derive(Debug)]
struct Open {
    directory: PathBuf,
    features: std::fs::File,
    tokens: Vec<u32>,
    prompt: Option<usize>,
    pending: Option<Pending>,
}

/// What one record was written as.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Written {
    pub(crate) directory: PathBuf,
    pub(crate) prompt: usize,
    pub(crate) positions: usize,
}

/// **The recorder of `--diagnostics dump-features`**: one record a seat, on disk as it grows.
#[derive(Debug)]
pub(crate) struct FeatureDump {
    directory: PathBuf,
    layers: Vec<usize>,
    hidden: usize,
    seats: Vec<Option<Open>>,
}

impl FeatureDump {
    /// A recorder writing under `directory` the residuals of `layers` (`hidden` values each).
    pub(crate) fn new(directory: PathBuf, layers: Vec<usize>, hidden: usize) -> Self {
        Self {
            directory,
            layers,
            hidden,
            seats: Vec::new(),
        }
    }

    /// The layers whose residuals a pass captures for this recorder, in dump order.
    pub(crate) fn layers(&self) -> &[usize] {
        &self.layers
    }

    /// The values one position's features hold: every target layer's residual side by side.
    pub(crate) fn width(&self) -> usize {
        self.layers.len() * self.hidden
    }

    fn slot(&mut self, seat: usize) -> &mut Option<Open> {
        if self.seats.len() <= seat {
            self.seats.resize_with(seat + 1, || None);
        }
        &mut self.seats[seat]
    }

    /// **The record a pass of `seat` from `first` continues**: a new one, in a newly claimed
    /// directory, at position zero; the open one where the pass starts where it stopped; none
    /// otherwise (and the open one is forgotten). Answers the directory when one was claimed.
    fn continued(&mut self, seat: usize, first: usize) -> io::Result<(bool, Option<PathBuf>)> {
        if first == 0 {
            *self.slot(seat) = None;
            let directory = claim(&self.directory)?;
            let features = std::fs::File::create(directory.join("features.f32"))?;
            *self.slot(seat) = Some(Open {
                directory: directory.clone(),
                features,
                tokens: Vec::new(),
                prompt: None,
                pending: None,
            });
            return Ok((true, Some(directory)));
        }
        let slot = self.slot(seat);
        if slot
            .as_ref()
            .is_some_and(|open| open.pending.is_none() && open.tokens.len() == first)
        {
            return Ok((true, None));
        }
        *slot = None;
        Ok((false, None))
    }

    /// **Records a pass of `seat`** fed `tokens` from position `first`, `features` holding
    /// [`Self::width`] values a token in token order, and the target's pick after the last token.
    /// `decode` is a decode step: the positions before the seat's first one are its prompt. Answers
    /// the directory a record starting at zero claimed.
    ///
    /// # Errors
    ///
    /// Features of another width, a last row that held no number, or a file that could not be
    /// written; the seat's record is forgotten.
    pub(crate) fn record(
        &mut self,
        seat: usize,
        first: usize,
        tokens: &[u32],
        features: &[f32],
        pick: Option<u32>,
        decode: bool,
    ) -> io::Result<Option<PathBuf>> {
        let outcome = self.record_or_fail(seat, first, tokens, features, pick, decode);
        if outcome.is_err() {
            *self.slot(seat) = None;
        }
        outcome
    }

    fn record_or_fail(
        &mut self,
        seat: usize,
        first: usize,
        tokens: &[u32],
        features: &[f32],
        pick: Option<u32>,
        decode: bool,
    ) -> io::Result<Option<PathBuf>> {
        if features.len() != tokens.len() * self.width() {
            return Err(io::Error::other(
                "a pass's features are not its rows' width",
            ));
        }
        let (continues, claimed) = self.continued(seat, first)?;
        if !continues {
            return Ok(None);
        }
        let (hidden, layers) = (self.hidden, self.layers.clone());
        let Some(open) = self.slot(seat).as_mut() else {
            return Ok(claimed);
        };
        if decode && open.prompt.is_none() {
            open.prompt = Some(open.tokens.len());
        }
        open.append(tokens, features, pick, hidden, &layers)?;
        Ok(claimed)
    }

    /// **Holds a verify pass of `seat`** fed `tokens` from `first`, with the pick after each row,
    /// until [`Self::commit`] keeps a prefix of it.
    ///
    /// # Errors
    ///
    /// Features or picks of another length, or a directory that could not be claimed.
    pub(crate) fn hold_verify(
        &mut self,
        seat: usize,
        first: usize,
        tokens: &[u32],
        features: &[f32],
        picks: Vec<Option<u32>>,
    ) -> io::Result<Option<PathBuf>> {
        if features.len() != tokens.len() * self.width() || picks.len() != tokens.len() {
            *self.slot(seat) = None;
            return Err(io::Error::other(
                "a verify's features or picks are not its rows'",
            ));
        }
        let (continues, claimed) = self.continued(seat, first)?;
        if let (true, Some(open)) = (continues, self.slot(seat).as_mut()) {
            if open.prompt.is_none() {
                open.prompt = Some(open.tokens.len());
            }
            open.pending = Some(Pending {
                tokens: tokens.to_vec(),
                features: features.to_vec(),
                picks,
            });
        }
        Ok(claimed)
    }

    /// **Keeps the first `kept` rows of `seat`'s held verify**: their tokens and features join the
    /// record and the pick after the last kept row is the target's next; none kept leaves the files
    /// as they were (the next step feeds the same pick again).
    ///
    /// # Errors
    ///
    /// A last kept row that held no number, or a file that could not be written; the seat's record
    /// is forgotten.
    pub(crate) fn commit(&mut self, seat: usize, kept: usize) -> io::Result<()> {
        let (width, hidden, layers) = (self.width(), self.hidden, self.layers.clone());
        let slot = self.slot(seat);
        let Some(open) = slot.as_mut() else {
            return Ok(());
        };
        let Some(pending) = open.pending.take() else {
            return Ok(());
        };
        let outcome = if kept > pending.tokens.len() {
            Err(io::Error::other(
                "a commit of more rows than the verify ran",
            ))
        } else if kept == 0 {
            Ok(())
        } else {
            open.append(
                &pending.tokens[..kept],
                &pending.features[..kept * width],
                pending.picks[kept - 1],
                hidden,
                &layers,
            )
        };
        if outcome.is_err() {
            *slot = None;
        }
        outcome
    }

    /// Forgets `seat`'s record: it moved in a way the record cannot follow. What it wrote stays.
    pub(crate) fn forget(&mut self, seat: usize) {
        *self.slot(seat) = None;
    }

    /// **Ends `seat`'s request**: its record (already on disk) is closed; answers what it holds,
    /// `None` when nothing was recorded.
    pub(crate) fn end(&mut self, seat: usize) -> Option<Written> {
        let open = self.slot(seat).take()?;
        let positions = open.tokens.len();
        (positions > 0).then(|| Written {
            directory: open.directory,
            prompt: open.prompt.unwrap_or(positions),
            positions,
        })
    }
}

impl Open {
    /// Appends `tokens`' rows to `features.f32` and rewrites `tokens.u32` (closed by `pick`) and
    /// `meta.txt`, so the three agree.
    fn append(
        &mut self,
        tokens: &[u32],
        features: &[f32],
        pick: Option<u32>,
        hidden: usize,
        layers: &[usize],
    ) -> io::Result<()> {
        let Some(pick) = pick else {
            return Err(io::Error::other(
                "the target's last row held no number: no pick closes tokens.u32",
            ));
        };
        let bytes: Vec<u8> = features
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.features.write_all(&bytes)?;
        self.tokens.extend_from_slice(tokens);
        let positions = self.tokens.len();
        let words: Vec<u8> = self
            .tokens
            .iter()
            .chain(std::iter::once(&pick))
            .flat_map(|token| token.to_le_bytes())
            .collect();
        std::fs::write(self.directory.join("tokens.u32"), words)?;
        let meta = format!(
            "source=apple-gpu hybrid engine, --diagnostics dump-features\nprompt_tokens={}\n\
             positions={positions}\ntokens={}\nhidden={hidden}\ntarget_layers={}\n",
            self.prompt.unwrap_or(positions),
            positions + 1,
            layers
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
        std::fs::write(self.directory.join("meta.txt"), meta)
    }
}

/// The first `<dir>/<n>` (`n` from 1) that did not exist, made now, so no two requests and no two
/// processes write one directory.
fn claim(directory: &Path) -> io::Result<PathBuf> {
    std::fs::create_dir_all(directory)?;
    for n in 1_u32.. {
        let candidate = directory.join(n.to_string());
        match std::fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::other("no free numbered directory"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(tokens: &[u32], width: usize) -> Vec<f32> {
        tokens
            .iter()
            .flat_map(|token| (0..width).map(move |index| *token as f32 + index as f32 / 64.0))
            .collect()
    }

    fn read_words(path: &Path) -> Vec<u32> {
        std::fs::read(path)
            .expect("written")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect()
    }

    fn scratch(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("tenta-feature-dump-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        directory
    }

    /// **A request of two prompt chunks, two decode steps and a verify that keeps two of three rows
    /// is on disk in the oracle's format, without its end**: `tokens.u32` one token longer than the
    /// positions and closed by the last kept row's pick, `features.f32` the rows in position order,
    /// `meta.txt` naming the prompt; a second request on the seat goes into the next numbered
    /// directory.
    ///
    /// **Mutation.** Append every verify row instead of the kept ones, or close with the pick before
    /// the verify: the token or the size assertion fails.
    #[test]
    fn a_request_is_written_in_the_oracles_format() {
        let directory = scratch("format");
        let mut dump = FeatureDump::new(directory.clone(), vec![1, 3], 4);
        let width = dump.width();
        let prompt = [10, 11, 12, 13, 14];
        let claimed = dump
            .record(
                0,
                0,
                &prompt[..3],
                &rows(&prompt[..3], width),
                Some(99),
                false,
            )
            .expect("recorded");
        assert_eq!(claimed, Some(directory.join("1")));
        for (first, tokens, pick, decode) in [
            (3, &prompt[3..], 20, false),
            (5, &[20][..], 21, true),
            (6, &[21][..], 22, true),
        ] {
            let claimed = dump
                .record(0, first, tokens, &rows(tokens, width), Some(pick), decode)
                .expect("recorded");
            assert_eq!(claimed, None);
        }
        dump.hold_verify(
            0,
            7,
            &[22, 23, 24],
            &rows(&[22, 23, 24], width),
            vec![Some(23), Some(30), Some(31)],
        )
        .expect("held");
        dump.commit(0, 2).expect("committed");
        // the files agree before the request ends
        let at = directory.join("1");
        let fed = [10, 11, 12, 13, 14, 20, 21, 22, 23];
        let mut expected = fed.to_vec();
        expected.push(30);
        assert_eq!(read_words(&at.join("tokens.u32")), expected);
        let features = std::fs::read(at.join("features.f32")).expect("written");
        assert_eq!(features.len(), fed.len() * width * 4);
        let values: Vec<f32> = features
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        assert_eq!(values, rows(&fed, width));
        let meta = std::fs::read_to_string(at.join("meta.txt")).expect("written");
        assert!(meta.lines().any(|line| line == "prompt_tokens=5"), "{meta}");
        assert!(meta.lines().any(|line| line == "positions=9"), "{meta}");
        assert!(
            meta.lines().any(|line| line == "target_layers=1,3"),
            "{meta}"
        );
        let written = dump.end(0).expect("a record");
        assert_eq!(
            written,
            Written {
                directory: at,
                prompt: 5,
                positions: 9
            }
        );

        // the next request on the seat starts at zero and is written beside the first
        dump.record(0, 0, &[1, 2], &rows(&[1, 2], width), Some(3), false)
            .expect("recorded");
        let second = dump.end(0).expect("a record");
        assert_eq!(second.directory, directory.join("2"));
        assert_eq!((second.prompt, second.positions), (2, 2));
        let _ = std::fs::remove_dir_all(&directory);
    }

    /// **A seat that did not start at zero, or skipped a position, is not followed** until it starts
    /// again at zero; a verify that keeps no row leaves the pick the next step feeds.
    #[test]
    fn a_record_follows_only_a_seat_that_started_at_zero() {
        let directory = scratch("follow");
        let mut dump = FeatureDump::new(directory.clone(), vec![0], 2);
        let width = dump.width();
        // attached at 16 (a prefix): never recorded, no directory
        dump.record(1, 16, &[5], &rows(&[5], width), Some(6), true)
            .expect("skipped");
        assert_eq!(dump.end(1), None);
        assert!(!directory.join("1").exists());
        // a gap: the record is forgotten
        dump.record(1, 0, &[1, 2], &rows(&[1, 2], width), Some(3), false)
            .expect("recorded");
        dump.record(1, 3, &[4], &rows(&[4], width), Some(5), true)
            .expect("skipped");
        assert_eq!(dump.end(1), None);
        // a verify that keeps nothing
        dump.record(1, 0, &[1, 2], &rows(&[1, 2], width), Some(3), false)
            .expect("recorded");
        dump.hold_verify(1, 2, &[3, 9], &rows(&[3, 9], width), vec![Some(4), Some(5)])
            .expect("held");
        dump.commit(1, 0).expect("committed");
        dump.record(1, 2, &[3], &rows(&[3], width), Some(4), true)
            .expect("recorded");
        let written = dump.end(1).expect("a record");
        assert_eq!(written.directory, directory.join("2"));
        assert_eq!(
            read_words(&written.directory.join("tokens.u32")),
            [1, 2, 3, 4]
        );
        // a last row of no number is refused and forgets the seat
        dump.record(1, 0, &[1], &rows(&[1], width), None, false)
            .expect_err("no pick");
        assert_eq!(dump.end(1), None);
        let _ = std::fs::remove_dir_all(&directory);
    }
}
