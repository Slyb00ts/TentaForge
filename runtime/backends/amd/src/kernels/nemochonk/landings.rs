// =============================================================================
// File: landings.rs
// Description: The way of a kept state from a card's record to the host pages of its prefix handle: a copy queue a card, beside the queues of the passes, which no step waits for.
// Example: let landing = landings.begin(&contexts, &copies)?; if landings.is_over(landing)? { ... }
// =============================================================================

//! A prompt that leaves a prefix handle has the state of its seat copied to host memory. That takes a card longer than a
//! millisecond over its link, and the prompt's first token and every seat's next one would wait for it. The card's DMA
//! engine makes the copy while the next pass runs.
//!
//! **What orders them.** The pass that wrote the record has ended, and the host has waited for it. The record is nobody's
//! until its copy is over, so no pass writes it ([`super::seats`]). The pages are written until then: whoever reads them,
//! has them for another handle or frees them waits first ([`Landings::settle`]).

use super::refused;
use super::seats::RecordCopy;
use crate::queue::sdma::{SdmaQueue, copy_linear};
use crate::submit::NativeContext;
use std::io;
use std::time::Duration;

/// How long a copy may run before its card is reported lost.
const DEADLINE: Duration = Duration::from_secs(120);

/// The copies of a card, numbered from zero, and how many of them are known to be over.
struct CardLandings {
    queue: SdmaQueue,
    over: u64,
}

impl CardLandings {
    fn is_over(&mut self, landing: u64) -> io::Result<bool> {
        if self.over <= landing && self.queue.completed(landing)? {
            self.over = landing + 1;
        }
        Ok(self.over > landing)
    }

    fn wait(&mut self, landing: u64) -> io::Result<()> {
        if self.over <= landing {
            self.queue.wait(landing, DEADLINE)?;
            self.over = landing + 1;
        }
        Ok(())
    }
}

/// The copies of a target's cards. A landing has the same number on all of them.
#[derive(Default)]
pub(super) struct Landings {
    cards: Vec<CardLandings>,
    begun: u64,
    /// Behind a landing that not every card took, the numbers name different copies.
    torn: bool,
}

impl Landings {
    /// Opens a queue on each card, unless they are open.
    pub(super) fn open<'a>(
        &mut self,
        cards: impl Iterator<Item = &'a NativeContext>,
    ) -> io::Result<()> {
        if self.cards.is_empty() {
            let cards = cards.map(|card| {
                let queue = SdmaQueue::create(card)?;
                Ok(CardLandings { queue, over: 0 })
            });
            self.cards = cards.collect::<io::Result<_>>()?;
        }
        Ok(())
    }

    /// Begins a landing, a copy a card, and answers its number.
    pub(super) fn begin(&mut self, copies: &[RecordCopy]) -> io::Result<u64> {
        if self.torn || self.cards.is_empty() || copies.len() != self.cards.len() {
            return Err(refused("a landing on other cards than the queues are of"));
        }
        self.torn = true;
        for (card, &(to, from, bytes)) in self.cards.iter_mut().zip(copies) {
            card.queue.submit(&copy_linear(to, from, bytes)?)?;
        }
        self.torn = false;
        self.begun += 1;
        Ok(self.begun - 1)
    }

    /// Whether a landing is over, without waiting.
    pub(super) fn is_over(&mut self, landing: u64) -> io::Result<bool> {
        for card in &mut self.cards {
            if !card.is_over(landing)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Waits for all that have begun.
    pub(super) fn settle(&mut self) -> io::Result<()> {
        let Some(last) = self.begun.checked_sub(1) else {
            return Ok(());
        };
        self.cards.iter_mut().try_for_each(|card| card.wait(last))
    }
}

/// The records and the pages may go once no copy is under way.
impl Drop for Landings {
    fn drop(&mut self) {
        let _over = self.settle();
    }
}
