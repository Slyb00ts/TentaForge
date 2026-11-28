// =============================================================================
// File: pass_hist.rs
// Description: A print-only diagnostic: a histogram of the token-row count of every pass the
//              mixed engine runs and of the MXFP4 program the planner chose for it.
// Example: tenta serve --diagnostics pass-histogram ...   (cumulative lines on stderr, the last one wins)
// =============================================================================

//! **Which pass widths and which MXFP4 programs a served cell really runs** (TF-P02-103).
//!
//! Off unless the host's `--diagnostics pass-histogram` asked for it. When on, [`pass`] counts every pass by kind (`verify`,
//! `step` or `prompt`), padded width and real rows, and [`program`] counts every MXFP4 product the
//! planner chooses for more than one token by (tokens, program). Both print their cumulative table
//! to stderr every 200 passes, so the last `pass-hist` block of a server log is the run's total.
//! Nothing here is read by the runtime and no decision depends on it.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::program::Program;

fn enabled() -> bool {
    crate::diagnostics::on(crate::diagnostics::Instrument::PassHistogram)
}

type PassKey = (&'static str, usize, usize);

fn passes() -> &'static Mutex<BTreeMap<PassKey, u64>> {
    static TABLE: OnceLock<Mutex<BTreeMap<PassKey, u64>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn programs() -> &'static Mutex<BTreeMap<(usize, String), u64>> {
    static TABLE: OnceLock<Mutex<BTreeMap<(usize, String), u64>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Counts one pass of `real` rows padded to `width`; `kind` is `verify`, `step` or `prompt`.
pub fn pass(kind: &'static str, width: usize, real: usize) {
    if !enabled() {
        return;
    }
    static COUNT: AtomicU64 = AtomicU64::new(0);
    if let Ok(mut table) = passes().lock() {
        *table.entry((kind, width, real)).or_insert(0) += 1;
    }
    if (COUNT.fetch_add(1, Ordering::Relaxed) + 1).is_multiple_of(200) {
        print();
    }
}

/// Counts one planner choice of an MXFP4 program for a product of `tokens` tokens.
pub fn program(tokens: usize, chosen: Program) {
    if !enabled() || tokens < 2 {
        return;
    }
    if let Ok(mut table) = programs().lock() {
        *table.entry((tokens, format!("{chosen:?}"))).or_insert(0) += 1;
    }
}

fn print() {
    let mut text = String::from("pass-hist begin\n");
    if let Ok(table) = passes().lock() {
        for ((kind, width, real), count) in table.iter() {
            text.push_str(&format!(
                "pass-hist pass kind={kind} width={width} real={real} count={count}\n"
            ));
        }
    }
    if let Ok(table) = programs().lock() {
        for ((tokens, program), count) in table.iter() {
            text.push_str(&format!(
                "pass-hist program tokens={tokens} program={program} calls={count}\n"
            ));
        }
    }
    text.push_str("pass-hist end");
    eprintln!("{text}");
}
