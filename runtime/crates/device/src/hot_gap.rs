// =============================================================================
// File: hot_gap.rs
// Description: The time a device stands without work between two words that give it work, and what the host did in it
//              (`--diagnostics hot-trace`).
// Example: hot_gap::begins(function); … hot_gap::ended(function, answered);
// =============================================================================

//! **What the host makes the device wait for.** [`crate::hot_trace`] says how long each part of a turn takes. Most of it runs
//! beside the device and costs nothing. This table counts only the time from the end of one word that runs the device to the
//! begin of the next, with no enqueued step in flight, and divides it by the two words, by the trace's parts and by the other
//! words called in it.
//!
//! It is an upper bound: a backend that runs work of its own behind a word's answer is counted as standing. Where a step is
//! in flight the time is not counted, so a step that ended before the next was enqueued is missed.

use crate::hot_trace::Point;
use crate::plugin::groups::GroupFunction;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

/// A longer time is a server that waits for a client.
const WAITS_FOR_WORK: Duration = Duration::from_millis(30);

type Sum = (u64, Duration);

/// The trace's parts and their sums so far.
type Parts = Vec<(&'static str, u64)>;

#[derive(Default)]
struct Gaps {
    /// How deep the words are nested.
    depth: usize,
    began: Option<Instant>,
    in_flight: usize,
    /// Since when the device stands, behind which word, and the trace's parts at that moment.
    stands: Option<(Instant, GroupFunction, Parts)>,
    /// The other words called since.
    called: Vec<(GroupFunction, Duration)>,
    between: BTreeMap<(GroupFunction, GroupFunction), Sum>,
    parts: BTreeMap<&'static str, Sum>,
    words: BTreeMap<GroupFunction, Sum>,
    waits: Sum,
}

thread_local! {
    static GAPS: RefCell<Gaps> = RefCell::default();
}

/// What a word does to the steps in flight, `None` where it gives the device no work.
fn runs(function: GroupFunction) -> Option<isize> {
    let name = format!("{function:?}");
    let starts = |some: &[&str]| some.iter().any(|start| name.starts_with(start));
    if starts(&["EnqueueStep"]) {
        Some(1)
    } else if starts(&["CollectStep"]) {
        Some(-1)
    } else if starts(&[
        "DecodeBatched",
        "Step",
        "Verify",
        "Prefill",
        "Draft",
        "CommitVerified",
    ]) && function != GroupFunction::VerifyCallRows
    {
        Some(0)
    } else {
        None
    }
}

fn add(sum: &mut Sum, time: Duration) {
    sum.0 += 1;
    sum.1 += time;
}

fn parts_now() -> Parts {
    Point::ALL
        .iter()
        .map(|(point, name)| (*name, crate::hot_trace::nanos_of(*point)))
        .collect()
}

/// A word begins. Does nothing while the trace is off.
pub fn begins(function: GroupFunction) {
    if !crate::hot_trace::enabled() {
        return;
    }
    GAPS.with_borrow_mut(|gaps| {
        gaps.depth += 1;
        if gaps.depth > 1 {
            return;
        }
        let now = Instant::now();
        gaps.began = Some(now);
        if runs(function).is_none() {
            return;
        }
        let called = std::mem::take(&mut gaps.called);
        let Some((since, behind, before)) = gaps.stands.take() else {
            return;
        };
        let stood = now.saturating_duration_since(since);
        if stood > WAITS_FOR_WORK {
            add(&mut gaps.waits, stood);
            return;
        }
        add(gaps.between.entry((behind, function)).or_default(), stood);
        for ((name, after), (_, before)) in parts_now().into_iter().zip(before) {
            let time = Duration::from_nanos(after.saturating_sub(before));
            // (a part that began before the time counted only ended in it)
            if !time.is_zero() && time <= stood {
                add(gaps.parts.entry(name).or_default(), time);
            }
        }
        for (word, time) in called {
            add(gaps.words.entry(word).or_default(), time);
        }
    });
}

/// The word `function` ended, and whether it was carried out.
pub fn ended(function: GroupFunction, answered: bool) {
    if !crate::hot_trace::enabled() {
        return;
    }
    GAPS.with_borrow_mut(|gaps| {
        gaps.depth = gaps.depth.saturating_sub(1);
        if gaps.depth > 0 {
            return;
        }
        let now = Instant::now();
        let took = (gaps.began.take()).map_or(Duration::ZERO, |began| now - began);
        let Some(flight) = runs(function) else {
            if gaps.stands.is_some() {
                gaps.called.push((function, took));
            }
            return;
        };
        if answered || flight < 0 {
            gaps.in_flight = gaps.in_flight.saturating_add_signed(flight);
        }
        gaps.stands = (gaps.in_flight == 0).then(|| (now, function, parts_now()));
    });
}

/// The table of the calling thread, and forgets it.
#[must_use]
pub fn take_lines() -> Vec<String> {
    GAPS.with_borrow_mut(|gaps| {
        let say = |what: &str, name: String, (count, time): Sum| {
            format!(
                "HOTGAP {what} {name} count={count} total_us={}",
                time.as_micros()
            )
        };
        let mut lines = Vec::new();
        for ((behind, next), sum) in std::mem::take(&mut gaps.between) {
            lines.push(say("between", format!("{behind:?}->{next:?}"), sum));
        }
        for (name, sum) in std::mem::take(&mut gaps.parts) {
            lines.push(say("part", name.to_owned(), sum));
        }
        for (word, sum) in std::mem::take(&mut gaps.words) {
            lines.push(say("word", format!("{word:?}"), sum));
        }
        if gaps.waits.0 > 0 {
            lines.push(say(
                "waits",
                "for-work".to_owned(),
                std::mem::take(&mut gaps.waits),
            ));
        }
        lines
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Only the words that run the device end a time without work**, and an enqueued step is in flight until it is collected.
    #[test]
    fn the_words_that_run_the_device_are_told_apart() {
        for (function, said) in [
            (GroupFunction::EnqueueStepGreedy, Some(1)),
            (GroupFunction::CollectStepGreedy, Some(-1)),
            (GroupFunction::StepRows, Some(0)),
            (GroupFunction::PrefillRows, Some(0)),
            (GroupFunction::Draft, Some(0)),
            (GroupFunction::VerifyGreedy, Some(0)),
            (GroupFunction::VerifyCallRows, None),
            (GroupFunction::GetSeatCapacity, None),
            (GroupFunction::ReserveSeat, None),
            (GroupFunction::PublishPrefix, None),
        ] {
            assert_eq!(runs(function), said, "{function:?}");
        }
    }
}
