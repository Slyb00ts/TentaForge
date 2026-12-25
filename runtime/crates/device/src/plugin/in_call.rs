// =============================================================================
// File: in_call.rs
// Description: Which plugin call each thread of this process is inside, and since when: what a watcher on another thread
//              reads when a serving loop has stopped inside a call that does not come back.
// Example: for call in in_call::open_calls() { eprintln!("{} for {:?}", call.function.name(), call.for_so_long); }
// =============================================================================

//! A call that never comes back says nothing: the thread that could say it is the one that is inside (Qwen4-35B-A3B on one
//! NVIDIA card, 2026-12-25: a launch waited in the driver for ever, 32 clients waited behind it, and the log was silent).
//! Every call of `super::ffi` is noted here before it crosses and struck out when it is back, a panic included.
//! **It costs a call one clock read and two locks nobody else holds**; a watcher takes them once a second.

use crate::plugin::groups::GroupFunction;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

type Noted = Option<Note>;

/// A call under way: which of the process's calls it is, its function and when it began.
#[derive(Clone, Copy)]
struct Note {
    number: u64,
    function: GroupFunction,
    since: Instant,
}

/// The calls the process has made so far.
static CALLS: AtomicU64 = AtomicU64::new(0);

/// One thread's place: the call it is inside.
struct Place {
    thread: String,
    call: Mutex<Noted>,
}

/// The places of the threads that ever made a call and still live.
static PLACES: Mutex<Vec<Weak<Place>>> = Mutex::new(Vec::new());

thread_local! {
    static PLACE: Arc<Place> = {
        let current = std::thread::current();
        let place = Arc::new(Place {
            thread: current.name().unwrap_or("unnamed").to_owned(),
            call: Mutex::new(None),
        });
        let mut places = locked(&PLACES);
        places.retain(|place| place.strong_count() > 0);
        places.push(Arc::downgrade(&place));
        place
    };
}

fn locked<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

/// **A call under way on this thread**, struck out when it is dropped. A call made inside another gives the outer one its
/// place back.
pub(crate) struct InCall {
    outer: Noted,
}

impl InCall {
    pub(crate) fn of(function: GroupFunction) -> Self {
        let now = Some(Note {
            number: CALLS.fetch_add(1, Ordering::Relaxed),
            function,
            since: Instant::now(),
        });
        // (a thread that is ending has no place any more: its calls go unnoted)
        let outer = PLACE
            .try_with(|place| std::mem::replace(&mut *locked(&place.call), now))
            .unwrap_or(None);
        Self { outer }
    }
}

impl Drop for InCall {
    fn drop(&mut self) {
        let outer = self.outer.take();
        let _ending = PLACE.try_with(|place| *locked(&place.call) = outer);
    }
}

/// A call that has not come back yet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenCall {
    /// Its place among the process's calls: two looks that read one number saw one call.
    pub number: u64,
    /// The thread that made it, by its name.
    pub thread: String,
    pub function: GroupFunction,
    pub for_so_long: Duration,
}

/// **The calls this process is inside**, the longest first.
#[must_use]
pub fn open_calls() -> Vec<OpenCall> {
    let places: Vec<Arc<Place>> = locked(&PLACES).iter().filter_map(Weak::upgrade).collect();
    let mut calls: Vec<OpenCall> = places
        .iter()
        .filter_map(|place| {
            let note = (*locked(&place.call))?;
            Some(OpenCall {
                number: note.number,
                thread: place.thread.clone(),
                function: note.function,
                for_so_long: note.since.elapsed(),
            })
        })
        .collect();
    calls.sort_by_key(|call| std::cmp::Reverse(call.for_so_long));
    calls
}

#[cfg(test)]
mod tests {
    use super::{InCall, open_calls};
    use crate::plugin::groups::GroupFunction;
    use std::sync::mpsc;

    fn of_thread(name: &str) -> Vec<(GroupFunction, u64)> {
        open_calls()
            .into_iter()
            .filter(|call| call.thread == name)
            .map(|call| (call.function, call.number))
            .collect()
    }

    /// Another thread reads the call a thread is inside; an inner call gives the outer one its place back, under the
    /// outer one's own number; a call that panicked and a thread that ended leave nothing behind.
    #[test]
    fn a_call_under_way_is_read_from_another_thread_and_struck_out_when_it_is_back() {
        const NAME: &str = "in-call-test";
        let (told, hears) = mpsc::channel::<()>();
        let (goes, waits) = mpsc::channel::<()>();
        let body = std::thread::Builder::new()
            .name(NAME.to_owned())
            .spawn(move || {
                let step = || {
                    told.send(()).expect("the test listens");
                    waits.recv().expect("the test goes on");
                };
                let outer = InCall::of(GroupFunction::OpenDevice);
                step();
                let inner = InCall::of(GroupFunction::Alloc);
                step();
                drop(inner);
                step();
                drop(outer);
                let caught = std::panic::catch_unwind(|| {
                    let _call = InCall::of(GroupFunction::Probe);
                    std::panic::resume_unwind(Box::new("a plugin that unwinds"));
                });
                assert!(caught.is_err());
                step();
            })
            .expect("a thread");
        let mut seen = Vec::new();
        for expected in [
            Some(GroupFunction::OpenDevice),
            Some(GroupFunction::Alloc),
            Some(GroupFunction::OpenDevice),
            None,
        ] {
            hears.recv().expect("the body tells");
            let calls = of_thread(NAME);
            assert!(calls.len() < 2);
            assert_eq!(calls.first().map(|call| call.0), expected);
            seen.extend(calls.first().map(|call| call.1));
            goes.send(()).expect("the body waits");
        }
        assert_eq!(seen[0], seen[2], "the outer call is the same call");
        assert_ne!(seen[0], seen[1], "the inner one is another");
        body.join().expect("the body ends");
        assert!(of_thread(NAME).is_empty());
    }
}
