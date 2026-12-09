// =============================================================================
// File: lib.rs
// Description: The host half of the routed-stream n-gram layer (profile kind 14, ADR-0068 §10.2 and its amendment of 2026-12-08), backend-neutral: the hash's constants derived from a checkpoint's configuration or taken from a file's own buffers, the rows of a token from it and the seat's previous ids under the end-of-text rule, the per-seat token history and the size of the convolution's history, the registered row encodings and their exact decoders, and the gather that reads a pass's rows from the table's file through the system's file cache and hands their values to a device.
// Example: let gather = NgramGather::new(hash, RowEncoding::Q4_0, 160)?; gather.rows_of(token, &mut seat, &mut rows); gather.gather(&mut table, &rows, &mut values)?;
// =============================================================================
#![forbid(unsafe_code)]

//! **What this crate is.** Every backend that serves profile kind 14 (Qwen3.8-Flash-Next, Qwen4-35B-A3B and every
//! other member of the `qwen4_exp` / `qwen4_moe` family) adds the n-gram table's rows to its stream at one layer. The
//! rows of a token are known when the token is chosen: the host derives them from the token and the seat's previous
//! ids ([`NgramHash`], [`NgramSeat`]), reads them from the table's home ([`TableRows`], [`TableFile`]), decodes them
//! ([`RowEncoding`]) and writes their values, concatenated in head order (bigram heads first), into the pass's input
//! rows ([`NgramGather`]). The card only reads those values; its convolution history over them is the seat's recurrent
//! state, whose rows [`PleConvolution::history_rows`] states.
//!
//! **One definition, independent of the oracle.** `tenta-reference`'s `qwen4_exp` oracle derives the same table on its
//! own (ADR-0002); the tests here pin Flash-Next's and Qwen4-35B-A3B's derivations to the buffers their checkpoints and
//! llama.cpp's GGUF files hold.

mod hash;
mod rows;
mod table;

pub use hash::{MAX_HEADS, MAX_ORDER, NgramConfig, NgramHash, NgramSeat, PleConvolution};
pub use rows::{AFFINE_BITS, AFFINE_GROUPS, AffineParameter, IQ4_NL_VALUES, RowEncoding};
pub use table::{NgramGather, PositionalRead, TableFile, TableRows};

/// **Why a table, a row or a read was refused**, each naming what it found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NgramError {
    /// The configuration or the buffers do not describe a table (a count of zero, an order past [`MAX_ORDER`], sizes
    /// that are not consecutive primes, offsets that are not their running sums, a multiplier that is even or past the
    /// vocabulary's bound, a padded row count below the heads' rows).
    Table(String),
    /// A row's bytes are not its encoding's row size for the width.
    RowLength { expected: usize, actual: usize },
    /// A width that is not whole blocks of the encoding.
    Width { encoding: RowEncoding, width: usize },
}

impl std::fmt::Display for NgramError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Table(why) => write!(formatter, "the n-gram table is refused: {why}"),
            Self::RowLength { expected, actual } => write!(
                formatter,
                "an n-gram row of {actual} bytes where its encoding writes {expected}"
            ),
            Self::Width { encoding, width } => write!(
                formatter,
                "an n-gram row of {width} values is not whole {} blocks",
                encoding.name()
            ),
        }
    }
}

impl std::error::Error for NgramError {}

impl From<NgramError> for std::io::Error {
    fn from(error: NgramError) -> Self {
        Self::new(std::io::ErrorKind::InvalidData, error.to_string())
    }
}
