// =============================================================================
// File: lib.rs
// Description: Whisper's host-side decision logic as pure functions: the token layout of each vocabulary size, the prompt a window starts with, the logit filters, language detection, the fallback and skip rules, how a window's tokens become segments and a seek, and how a long recording is cut into independent pieces.
// Example: let layout = tenta_whisper::TokenLayout::from_vocab_size(51_865)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! **What this crate is.** `TF-P02-081` slice 3 (`evidence/TF-P02-081/backend-neutral-contract-20261027.md` §3.3):
//! the part of speech recognition that decides tokens, written once for every backend. A backend returns a logits
//! row; everything here that turns rows into text, timestamps and the next window is a function of integers and
//! rows, so two backends differ only where their logits differ.
//!
//! The rules transcribe the reference implementation's (`openai/whisper` `decoding.py` and `transcribe.py`); each
//! function names the rule it is and carries a table test whose expectations were worked out from that source, not
//! from this code.

pub mod decision;
pub mod filters;
pub mod format;
pub mod pieces;
pub mod prompt;
pub mod segments;
pub mod tokens;
pub mod transcribe;

pub use tokens::{Task, TokenLayout};

#[cfg(test)]
mod tests;
