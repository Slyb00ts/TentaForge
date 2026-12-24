//! **What an ended request kept is freed beside the rounds** (TF-P02-142).
//!
//! A request keeps a few records of every step until its end: its commits, their outbox records, the consumed
//! authorizations and the submission journal. Freed where the request ends, they held the decode round of every other client
//! for a time that grows with the answer. One thread of the process frees them.

use std::sync::OnceLock;
use std::sync::mpsc::{Sender, channel};

/// The way to the thread that frees, or none where the system gave no thread.
static FREES: OnceLock<Option<Sender<Box<dyn Send>>>> = OnceLock::new();

/// Hands `kept` to the thread that frees. Without that thread it is freed here.
pub(crate) fn free_beside_the_rounds(kept: impl Send + 'static) {
    let to = FREES.get_or_init(|| {
        let (to, ended) = channel::<Box<dyn Send>>();
        std::thread::Builder::new()
            .name("ended-requests".to_owned())
            .spawn(move || ended.into_iter().for_each(drop))
            .ok()
            .map(|_| to)
    });
    if let Some(to) = to {
        // a refused send hands the value back, and it is freed with the refusal
        drop(to.send(Box::new(kept)));
    }
}
