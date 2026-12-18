//! **A row a plugin word answered with no number in it, named where the word answered it.**
//!
//! The serving core refuses a step whose row holds no number (`was handed a row with no number in
//! it`, [`crate::sampling`]) long after the word that produced it returned: by then nothing says
//! which word it was, which seat, which position or which call shape. This module names it on the
//! spot, on standard error, the first [`NAMED_MOST`] times in a process:
//!
//! `tenta no-number-row word=<word> entry=<index> slot=<seat> position=<position> answer=<what> call=[<entries>]`
//!
//! where `call` lists every entry of the same call (`slot@first+tokens` for a prompt chunk or a
//! verify run, `slot@position` for a step), so the call can be replayed as it was made.
//!
//! **What it reads.** Every device pick of `step_greedy`, `collect_step_greedy` and
//! `verify_greedy` (a comparison of the token a record), and every deciding prompt row of
//! `prefill_rows` and of the single prompt word (one scan of a row a prompt chunk, which the core
//! scans again anyway). Decode rows answered as rows (a sampled seat's road) are not scanned: that
//! would add a scan a row to every sampled step. A diagnostic of the failure path: it changes no
//! answer, no refusal and no seat, and costs nothing beyond the comparison when no row is wrong.
//! It has no switch.

use std::sync::atomic::{AtomicUsize, Ordering};

use tenta_device::plugin::repr::GreedyPickRepr;

/// How many rows a process names; the first are the ones that matter.
pub(crate) const NAMED_MOST: usize = 64;

static NAMED: AtomicUsize = AtomicUsize::new(0);

/// Names every pick of `picks` that is no token; `entry(index)` is the seat and position of the
/// call's `index`-th pick, `call` the call's whole shape (built only when a pick is named).
pub(crate) fn picks(
    word: &'static str,
    picks: &[GreedyPickRepr],
    entry: impl Fn(usize) -> (u32, u64),
    call: impl Fn() -> String,
) {
    for (index, pick) in picks.iter().enumerate() {
        // a row with no number, or no candidate above negative infinity (its record names a word at negative infinity)
        if pick.chosen().is_none() {
            let (slot, position) = entry(index);
            name(
                word,
                index,
                slot,
                position,
                &format!("pick-no-token candidates={}", pick.candidates),
                &call,
            );
        }
    }
}

/// Names a row holding a value that is not a number; `index` is its place among the call's rows.
pub(crate) fn row(
    word: &'static str,
    index: usize,
    row: &[f32],
    entry: impl Fn(usize) -> (u32, u64),
    call: impl Fn() -> String,
) {
    if !row.iter().any(|value| value.is_nan()) {
        return;
    }
    let nan = row.iter().filter(|value| value.is_nan()).count();
    let (slot, position) = entry(index);
    name(
        word,
        index,
        slot,
        position,
        &format!("row nan={nan} of={}", row.len()),
        &call,
    );
}

/// Names a speech row a backend answered as holding no number (group 51's `SPEECH_STOP_NO_NUMBER`): its stop logits or
/// its samples were not finite; `index` is its place among the call's rows, `patch` the patch it was to speak.
pub(crate) fn speech(index: usize, slot: u32, patch: u32, call: impl Fn() -> String) {
    name(
        "step_speech_rows",
        index,
        slot,
        u64::from(patch),
        "speech-patch-no-number",
        &call,
    );
}

fn name(
    word: &'static str,
    index: usize,
    slot: u32,
    position: u64,
    answer: &str,
    call: &dyn Fn() -> String,
) {
    if NAMED.fetch_add(1, Ordering::Relaxed) < NAMED_MOST {
        eprintln!(
            "tenta no-number-row word={word} entry={index} slot={slot} position={position} \
             answer={answer} call=[{}]",
            call()
        );
    }
}

/// `slot@first+tokens` entries of a call, space separated.
pub(crate) fn chunks<'a>(entries: impl Iterator<Item = (u32, u64, usize)> + 'a) -> String {
    entries
        .map(|(slot, first, tokens)| format!("{slot}@{first}+{tokens}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// `slot@position` entries of a call, space separated.
pub(crate) fn steps<'a>(entries: impl Iterator<Item = (u32, u64)> + 'a) -> String {
    entries
        .map(|(slot, position)| format!("{slot}@{position}"))
        .collect::<Vec<_>>()
        .join(" ")
}
