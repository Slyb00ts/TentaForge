// =============================================================================
// File: oracle_rows.rs
// Description: The CPU oracle's rows of a prompt with what a device's row is held to by them: the oracle's drift on the row and the change of its top two's gap over the draws, kept in a directory for the next run (ADR-0016 amendment of 2026-12-05).
// Example: let rows = OracleRows::of(&metadata, &constants, &weights, 2048, "amd", directory)?.held(&prompt, &decodes)?;
// =============================================================================

//! **Why the drift is kept and the oracle is not.** A row's bound is the largest distance of twelve draws from the oracle's
//! own row, so a prompt costs thirteen runs of the model on the CPU, over an hour for a card test of four models, and the
//! draws answer the same bits every time. A directory keeps what they answered: a file a case, named by the hash of the
//! image, the oracle's source, the arithmetic, the window and the tokens. The oracle's own rows are computed on every run and
//! compared with the digest the file holds; a file of other rows is not read but written anew. The shortest case is drawn on
//! every run too, and where its draws answer other figures than its file holds, no file of the image is read. Draws that are
//! computed again are said on stderr.

use crate::gemma4_oracle::{
    DRIFT_DRAWS, DeclaredArithmetic, declared_arithmetic_of, model_logits, model_logits_drawn,
};
use sha2::{Digest, Sha256};
use std::io;
use std::path::{Path, PathBuf};
use tenta_execution_artifact::ResidentMetadata;

/// The definition of the draws, whose hash every file's name takes in: a changed one finds no file.
const DEFINITION: &str = include_str!("gemma4_oracle.rs");

/// **A row of the oracle and what it holds a device's row to.**
#[derive(Clone, Debug, PartialEq)]
pub struct HeldRow {
    /// The oracle's logits.
    pub logits: Vec<f32>,
    /// The largest distance of a draw from them, over their largest magnitude ([`relative_to`]).
    pub drift: f64,
    /// The largest change over the draws of the gap between their two largest values.
    pub gap_change: f64,
}

impl HeldRow {
    /// What a device's row may lie from the oracle's: twice the drift.
    #[must_use]
    pub fn bound(&self) -> f64 {
        2.0 * self.drift
    }
    /// The gap between the two largest values.
    #[must_use]
    pub fn gap(&self) -> f64 {
        gap_of(&self.logits, top_two(&self.logits))
    }
    /// **The oracle's top two lie closer than twice what its own drift moves them by**: such a row holds no greedy token.
    #[must_use]
    pub fn near_tie(&self) -> bool {
        self.gap() < 2.0 * self.gap_change
    }
}

/// The oracle over one image, and the directory of its kept draws.
pub struct OracleRows<'image> {
    metadata: &'image ResidentMetadata,
    constants: &'image [u8],
    weights: &'image [u8],
    capacity: usize,
    arithmetic: DeclaredArithmetic,
    directory: PathBuf,
    /// The hash of the definition, the image and the arithmetic, which every file's name starts from.
    image: Sha256,
    /// The files of this image hold what the draws answer today.
    trusted: bool,
}

impl<'image> OracleRows<'image> {
    /// The oracle over the image a load uploads, in a seat of `capacity` positions, its draws in the arithmetic `backend`
    /// declares. `directory` is made where it is missing.
    ///
    /// # Errors
    ///
    /// A backend with no declared arithmetic, a refused image, or the directory's own error.
    pub fn of(
        metadata: &'image ResidentMetadata,
        constants: &'image [u8],
        weights: &'image [u8],
        capacity: usize,
        backend: &str,
        directory: &Path,
    ) -> io::Result<Self> {
        let arithmetic = declared_arithmetic_of(backend)
            .ok_or_else(|| io::Error::other(format!("{backend} declares no arithmetic")))?;
        std::fs::create_dir_all(directory)?;
        let mut image = Sha256::new();
        for part in [DEFINITION.as_bytes(), constants, weights] {
            image.update((part.len() as u64).to_le_bytes());
            image.update(part);
        }
        image.update(format!("{arithmetic:?} {DRIFT_DRAWS} {capacity}"));
        let mut oracle = Self {
            metadata,
            constants,
            weights,
            capacity,
            arithmetic,
            directory: directory.to_owned(),
            image,
            trusted: false,
        };
        let shortest: [u32; 1] = [2];
        let rows = oracle.rows(&shortest, &[])?;
        let drawn = oracle.drawn(&rows, &shortest, &[])?;
        let file = oracle.file(&shortest, &[]);
        oracle.trusted = read(&file, &rows)?.is_some_and(|kept| kept == drawn);
        write(&file, &rows, &drawn)?;
        Ok(oracle)
    }

    /// The oracle's rows alone: one of the prompt's last token, then one a decode token.
    ///
    /// # Errors
    ///
    /// As [`model_logits`].
    pub fn rows(&self, prompt: &[u32], decodes: &[u32]) -> io::Result<Vec<Vec<f32>>> {
        model_logits(
            self.metadata,
            self.constants,
            self.weights,
            self.capacity,
            prompt,
            decodes,
        )
    }

    /// The oracle's own greedy answer to `prompt`, `count` tokens.
    ///
    /// # Errors
    ///
    /// As [`model_logits`].
    pub fn greedy(&self, prompt: &[u32], count: usize) -> io::Result<Vec<u32>> {
        let mut answer = Vec::new();
        for _ in 0..count {
            let rows = self.rows(prompt, &answer)?;
            let last = rows.last().map_or(0, |row| top_two(row).0);
            answer.push(u32::try_from(last).map_err(io::Error::other)?);
        }
        Ok(answer)
    }

    /// **The rows of `prompt` and `decodes` with their drift**, the draws from the directory where it holds them.
    ///
    /// # Errors
    ///
    /// As [`model_logits`], or the directory's own error.
    pub fn held(&self, prompt: &[u32], decodes: &[u32]) -> io::Result<Vec<HeldRow>> {
        let rows = self.rows(prompt, decodes)?;
        let file = self.file(prompt, decodes);
        let kept = if self.trusted {
            read(&file, &rows)?
        } else {
            None
        };
        let figures = match kept {
            Some(figures) => figures,
            None => {
                eprintln!(
                    "the oracle's drift on {} tokens is drawn again: {} is missing or of another oracle",
                    prompt.len(),
                    file.display()
                );
                let drawn = self.drawn(&rows, prompt, decodes)?;
                write(&file, &rows, &drawn)?;
                drawn
            }
        };
        let held = rows.into_iter().zip(figures);
        Ok(held
            .map(|(logits, [drift, gap_change])| HeldRow {
                logits,
                drift,
                gap_change,
            })
            .collect())
    }

    /// The drift and the gap's change of each row, over every draw.
    fn drawn(
        &self,
        rows: &[Vec<f32>],
        prompt: &[u32],
        decodes: &[u32],
    ) -> io::Result<Vec<[f64; 2]>> {
        let mut figures = vec![[0.0_f64; 2]; rows.len()];
        for draw in 0..DRIFT_DRAWS {
            let drawn = model_logits_drawn(
                self.metadata,
                self.constants,
                self.weights,
                self.capacity,
                prompt,
                decodes,
                draw,
                self.arithmetic,
            )?;
            for ([drift, change], (row, drawn)) in figures.iter_mut().zip(rows.iter().zip(&drawn)) {
                let two = top_two(row);
                *drift = drift.max(relative_to(drawn, row));
                *change = change.max((gap_of(row, two) - gap_of(drawn, two)).abs());
            }
        }
        Ok(figures)
    }

    fn file(&self, prompt: &[u32], decodes: &[u32]) -> PathBuf {
        let mut name = self.image.clone();
        for tokens in [prompt, decodes] {
            name.update((tokens.len() as u64).to_le_bytes());
            for token in tokens {
                name.update(token.to_le_bytes());
            }
        }
        self.directory
            .join(format!("{}.drift", hex(&name.finalize())))
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The digest of the rows' bits.
fn digest(rows: &[Vec<f32>]) -> String {
    let mut digest = Sha256::new();
    for row in rows {
        digest.update((row.len() as u64).to_le_bytes());
        for value in row {
            digest.update(value.to_le_bytes());
        }
    }
    hex(&digest.finalize())
}

/// What `file` keeps for `rows`: their digest on the first line, then a line a row with the bits of its two figures. `None`
/// where there is no file, or one of other rows.
fn read(file: &Path, rows: &[Vec<f32>]) -> io::Result<Option<Vec<[f64; 2]>>> {
    let text = match std::fs::read_to_string(file) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    let mut lines = text.lines();
    if lines.next() != Some(&digest(rows)) {
        return Ok(None);
    }
    let figures: Option<Vec<[f64; 2]>> = lines
        .map(|line| {
            let (drift, change) = line.split_once(' ')?;
            let figure = |bits| u64::from_str_radix(bits, 16).ok().map(f64::from_bits);
            Some([figure(drift)?, figure(change)?])
        })
        .collect();
    Ok(figures.filter(|figures| figures.len() == rows.len()))
}

/// Keeps `figures` beside the digest of `rows`: whole or not at all, by a rename.
fn write(file: &Path, rows: &[Vec<f32>], figures: &[[f64; 2]]) -> io::Result<()> {
    let mut text = digest(rows) + "\n";
    for [drift, change] in figures {
        text += &format!("{:016x} {:016x}\n", drift.to_bits(), change.to_bits());
    }
    let part = file.with_extension(format!("part-{}", std::process::id()));
    std::fs::write(&part, text)?;
    std::fs::rename(part, file)
}

/// A row's largest difference from `want` over `want`'s largest magnitude.
#[must_use]
pub fn relative_to(got: &[f32], want: &[f32]) -> f64 {
    let largest = want
        .iter()
        .fold(0.0_f64, |held, value| held.max(f64::from(*value).abs()));
    got.iter()
        .zip(want)
        .map(|(got, want)| f64::from(*got - *want).abs())
        .fold(0.0_f64, f64::max)
        / largest
}

/// The indices of a row's two largest values, the largest first, the first of equal ones; the row holds two or more.
#[must_use]
pub fn top_two(row: &[f32]) -> (usize, usize) {
    let (mut first, mut second) = (0, usize::MAX);
    for (index, value) in row.iter().enumerate().skip(1) {
        if *value > row[first] {
            (first, second) = (index, first);
        } else if second == usize::MAX || *value > row[second] {
            second = index;
        }
    }
    (first, second)
}

fn gap_of(row: &[f32], (first, second): (usize, usize)) -> f64 {
    f64::from(row[first]) - f64::from(row[second])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A file is read for the rows it was written for and for no others**, its figures bit for bit.
    ///
    /// **Mutations caught:** the digest not compared; a figure written in decimals; a file short of a row read.
    #[test]
    fn a_kept_drift_is_read_for_its_own_rows_alone() {
        let name = format!("oracle-rows-{}", std::process::id());
        let file = std::env::temp_dir().join(name);
        let rows = vec![vec![1.0_f32, 3.0, 2.0], vec![0.1, -0.0, 0.3]];
        let figures = vec![[1.0 / 3.0, 5e-324], [0.0, 7.25]];
        assert_eq!(read(&file, &rows).expect("no file"), None);
        write(&file, &rows, &figures).expect("written");
        assert_eq!(read(&file, &rows).expect("read"), Some(figures.clone()));
        let mut other = rows.clone();
        other[1][1] = 0.0;
        assert_eq!(read(&file, &other).expect("read"), None);
        write(&file, &rows, &figures[..1]).expect("written");
        assert_eq!(read(&file, &rows).expect("read"), None);
        std::fs::remove_file(file).expect("removed");
    }

    /// **A near-tie is a gap under twice what the draws move it by**, and the bound is twice the drift.
    #[test]
    fn a_row_is_a_near_tie_within_twice_its_gaps_change() {
        let row = |gap_change| HeldRow {
            logits: vec![1.0, 4.0, -8.0, 3.5],
            drift: 0.25,
            gap_change,
        };
        assert_eq!(top_two(&row(0.0).logits), (1, 3));
        assert_eq!(
            [0.25, 0.26].map(|change| row(change).near_tie()),
            [false, true]
        );
        assert_eq!(row(0.0).bound(), 0.5);
        assert_eq!(relative_to(&[1.0, 4.0, -7.0, 3.5], &row(0.0).logits), 0.125);
    }
}
