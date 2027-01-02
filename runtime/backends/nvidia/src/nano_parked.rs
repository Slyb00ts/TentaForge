// =============================================================================
// File: nano_parked.rs
// Description: A Nano seat on its way out of the cards of its span and back: its record and its cache blocks, in one piece of
//              page-locked host memory.
// Example: span.move_seat(seat, &blocks, (&store, 0), CopyDirection::Out)?;
// =============================================================================

//! A seat that waits in host memory while others need its blocks keeps what it stands on, bit for bit: the record of its
//! recurrent layers and every block that it has. Each stage has its part, the parts lie behind one another in the order of
//! the layers, and a part has the record first and the blocks behind it, in the order of the seat's positions. So the seat
//! comes back into any blocks, and every card moves its part at once.

use super::{NanoSpan, Stage, StageCard, invalid, pages::part};
use crate::driver::PinnedBuffer;
use crate::engine::EngineError;
use crate::engine::copy_queue::{CopyRefused, copy_admitted};
use crate::nano_arena::every_layer;
use crate::nano_seats::block_bytes;
use crate::span_queue::StageQueues;
use std::sync::Arc;
use tenta_pool_runtime::transfer::{CopyDirection, block_runs};

impl StageCard {
    /// Copy this card's part of a seat, and wait for it.
    fn move_seat(
        &mut self,
        (seat, position): (usize, usize),
        blocks: &[u32],
        (store, at): (&PinnedBuffer, usize),
        way: CopyDirection,
    ) -> Result<(), EngineError> {
        let layers = self.session.layers();
        let (record, block) = (part(&layers)?, block_bytes(&layers));
        let at = at + record.start + blocks.len() * block_bytes(&(0..layers.start));
        let link = &self.link;
        match way {
            CopyDirection::Out => self.session.state(seat)?.read_async(store, at, link)?,
            CopyDirection::In => {
                let state = self.session.state_at(seat, position)?;
                state.write_async(store, at, link)?;
            }
        }
        if let Some(cache) = self.session.seats().cache() {
            let mut at = at + record.len();
            for (first, count) in block_runs(blocks) {
                let own = cache.view(first as usize * block, count * block)?;
                match way {
                    CopyDirection::Out => own.read_async(store, at, link)?,
                    CopyDirection::In => own.write_async(store, at, link)?,
                }
                at += own.len();
            }
        }
        Ok(link.synchronize()?)
    }
}

/// Run `copy` on every stage behind what it has, and wait for all of them, if the seat is admitted and the stages stand. A stage
/// that fails is heard while the others may still copy, so from the first job on no error says that the cards are at rest. A
/// span that failed before gets no job: it is refused before any copy, however often it is asked.
fn copy_on_every_stage<S, A, J>(
    queues: &StageQueues<S>,
    admitted: Result<A, EngineError>,
    job: impl FnOnce(A) -> J,
) -> Result<(), CopyRefused>
where
    S: Send + 'static,
    J: Fn(&mut S) -> Result<(), EngineError> + Clone + Send + 'static,
{
    let stands = |admitted| queues.standing().map(|()| admitted);
    copy_admitted(admitted.and_then(stands), |admitted| {
        queues.ask(job(admitted)).map(|_| ())
    })
}

impl NanoSpan {
    /// The bytes that a seat with so many blocks takes in host memory.
    pub(crate) fn seat_bytes(&self, blocks: usize) -> usize {
        self.page_bytes() + blocks * block_bytes(&every_layer())
    }

    /// Copy the seat between the cards and `store`, where it lies from `at` on, and wait for it. A seat that comes back stands
    /// where [`Self::start_at`] put it. Every pass before this one has ended with the blocks: a seat gives none away sooner.
    ///
    /// # Errors
    /// [`CopyRefused::Before`] for a seat without a record, a seat that lost its numbers, a place past the store and a span that
    /// failed before, [`CopyRefused::Begun`] for the failure of a stage.
    pub(crate) fn move_seat(
        &self,
        seat: usize,
        blocks: &[u32],
        (store, at): (&Arc<PinnedBuffer>, usize),
        way: CopyDirection,
    ) -> Result<(), CopyRefused> {
        let end = at.checked_add(self.seat_bytes(blocks.len()));
        let lies_in = |known| match end {
            Some(end) if end <= store.len() => Ok(known),
            _ => Err(invalid()),
        };
        let admitted = self.admit_page(seat, self.page_bytes()).and_then(lies_in);
        copy_on_every_stage(&self.queues, admitted, |known| {
            let (blocks, store): (Arc<[u32]>, _) = (blocks.into(), Arc::clone(store));
            move |stage: &mut Stage| {
                if stage.waits_for(known.behind).is_some() {
                    stage.walk(None)?;
                }
                let stands = (seat, known.position);
                stage.card.move_seat(stands, &blocks, (&store, at), way)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::span_queue::Idle;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    /// A stage that tells when it copies, and copies until it is let go.
    struct Copier {
        index: usize,
        began: mpsc::Sender<usize>,
        go: mpsc::Receiver<()>,
    }

    /// **The failure of one stage says nothing of the others.** The first, the second or the last one fails once every other stage
    /// copies. The span hears the stages in their order, so the ones behind the failed one still copy when it answers, and end only
    /// later. The answer has to be that copies began. From then on the span refuses before any copy, however often it is asked,
    /// and so does an admission that fails.
    ///
    /// **Mutation.** Ask whether the stages stand only inside the copy, or answer a failed stage as one refused before: this fails.
    #[test]
    fn a_stage_that_fails_leaves_the_others_copying() {
        const STAGES: usize = 4;
        for sick in [0, 1, STAGES - 1] {
            let (began, heard) = mpsc::channel();
            let (stages, lets): (Vec<_>, Vec<_>) = (0..STAGES)
                .map(|index| {
                    let (gate, go) = mpsc::channel();
                    let began = began.clone();
                    (Copier { index, began, go }, gate)
                })
                .unzip();
            let heard = Arc::new(Mutex::new(heard));
            let ended = Arc::new(AtomicUsize::new(0));
            let asked = Arc::new(AtomicUsize::new(0));
            let queues = StageQueues::new(stages, |_| Ok(Idle::Rests), || {}).unwrap();
            // dropped before the queues, so that a stage that waits ends with the test that fails
            let lets = lets;
            let refused = copy_on_every_stage(&queues, Err::<(), _>("no record".into()), |()| {
                |_: &mut Copier| panic!("a job behind a refused admission")
            });
            assert!(matches!(refused, Err(CopyRefused::Before(_))));
            let copy = || {
                let (heard, ended, asked) =
                    (Arc::clone(&heard), Arc::clone(&ended), Arc::clone(&asked));
                move |stage: &mut Copier| {
                    asked.fetch_add(1, Ordering::SeqCst);
                    if stage.index == sick {
                        // it fails once all the others copy
                        let heard = heard.lock().unwrap();
                        for _ in 1..STAGES {
                            heard.recv().unwrap();
                        }
                        return Err("a card failed".into());
                    }
                    stage.began.send(stage.index).unwrap();
                    stage.go.recv().unwrap();
                    ended.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
            };
            for gate in &lets[..sick] {
                gate.send(()).unwrap();
            }
            let lost = copy_on_every_stage(&queues, Ok(()), |()| copy());
            assert!(matches!(lost, Err(CopyRefused::Begun(_))), "stage {sick}");
            assert_eq!(ended.load(Ordering::SeqCst), sick, "the rest still copy");
            // the stage's thread writes the fault down a moment after the failed copy was heard
            let deadline = Instant::now() + Duration::from_secs(10);
            while queues.standing().is_ok() {
                assert!(Instant::now() < deadline, "the span failed");
                std::thread::yield_now();
            }
            for _ in 0..9 {
                let again = copy_on_every_stage(&queues, Ok(()), |()| copy());
                assert!(matches!(again, Err(CopyRefused::Before(_))), "stage {sick}");
            }
            for gate in &lets {
                let _ = gate.send(());
            }
            drop(queues);
            assert_eq!(ended.load(Ordering::SeqCst), STAGES - 1);
            assert_eq!(asked.load(Ordering::SeqCst), STAGES, "no job behind it");
        }
    }
}
