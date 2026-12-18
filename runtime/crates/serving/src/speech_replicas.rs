// =============================================================================
// File: speech_replicas.rs
// Description: One speech model served by several replicas behind one name (ADR-0071): each replica its own card and its own round on a thread of its own, a request handed to the least-loaded replica and kept there for its whole life.
// Example: let mut group = SpeechReplicas::new(vec![on_card_0, on_card_1])?; server.serve_speaking(&http, &mut [&mut group], 0, &mut report)?;
// =============================================================================

//! **A speech model's replicas behind one name.** Each replica is a whole [`SpeechModel`] (a
//! [`crate::patch_model::PatchSpeechModel`] on a card of its own) and speaks its own requests in its own rounds, exactly
//! as it does served alone. The replicas run through [`overlapping`], one body a replica: one body's host code at a time,
//! and that put down only across a plugin step word's crossing, so the cards compute together and nothing else overlaps
//! (the shape of the text road's replica turns, TF-P02-117).
//!
//! The group holds the one intake the loop hands it. A request is handed to the least-loaded replica, judged by the
//! requests it holds (handed and not yet finished), then by the requests waiting for it, then by its index, and it stays
//! on that replica until it is finished: a request's audio is a function of its prompt, its seed and its own patch index
//! on the replica's device, never of another replica. A replica with nothing in hand waits for work with its baton put
//! down, so another replica's host turn runs meanwhile; only when every replica waits and nothing is handed out does one
//! of them wait on the loop's intake itself. A replica that fails ends the group: nothing more is taken, every request
//! still waiting for a replica is refused, the others finish what they hold, and the first failure is the answer.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::time::Duration;

use tenta_device::plugin::overlap::{overlapping, without_baton};

use crate::error::{ServingRefusal, ServingResult, SpeechCode};
use crate::speech_route::{
    OwnedVoiceRequest, SpeechAnswer, SpeechModel, SpeechRequest, VoiceAnswer, VoiceRequest,
};

/// How long a replica with nothing in hand waits, its baton put down, before it looks at the intake again: a request
/// that arrives while another replica is in its round is taken within this.
const IDLE_LOOK: Duration = Duration::from_micros(250);

/// **One speech model's replicas behind one name**: see the module.
pub struct SpeechReplicas<M> {
    replicas: Vec<M>,
}

impl<M: SpeechModel> SpeechReplicas<M> {
    /// The group of `replicas`, served under the first one's name.
    ///
    /// # Errors
    ///
    /// No replica, or replicas served under different names or reading their input differently.
    pub fn new(replicas: Vec<M>) -> ServingResult<Self> {
        let refused = |reason: &str| ServingRefusal::ExecutorRefused {
            subject: "a speech model's replicas",
            reason: reason.to_owned(),
        };
        let Some(first) = replicas.first() else {
            return Err(refused("a group of no replica"));
        };
        if replicas.iter().any(|replica| {
            replica.model() != first.model() || replica.reads_text() != first.reads_text()
        }) {
            return Err(refused("replicas of different models"));
        }
        Ok(Self { replicas })
    }

    /// The replicas, in the order they were given.
    #[must_use]
    pub fn replicas(&self) -> &[M] {
        &self.replicas
    }

    /// **Every replica speaks the requests handed to it**, `part` where the loop takes parts.
    fn speak(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedVoiceRequest, usize)>,
        part: Option<&mut dyn FnMut(usize, VoiceAnswer) -> bool>,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<()> {
        let count = self.replicas.len();
        let hand = RefCell::new(Hand {
            intake,
            open: true,
            failed: false,
            held: vec![0; count],
            waiting: (0..count).map(|_| VecDeque::new()).collect(),
            idle: vec![false; count],
        });
        let answer = RefCell::new(Answer { part, finish });
        let (hand, answer) = (&hand, &answer);
        let bodies: Vec<Box<dyn FnOnce() -> ServingResult<()> + '_>> = self
            .replicas
            .iter_mut()
            .enumerate()
            .map(|(index, replica)| {
                Box::new(move || {
                    let mut take = |block: bool| Hand::take(hand, index, block);
                    let mut finish = |tag: usize, result: ServingResult<VoiceAnswer>| {
                        hand.borrow_mut().finished(index);
                        (answer.borrow_mut().finish)(tag, result);
                    };
                    let streams = answer.borrow().part.is_some();
                    let spoken = if streams {
                        let mut part = |tag: usize, piece: VoiceAnswer| {
                            answer
                                .borrow_mut()
                                .part
                                .as_mut()
                                .is_some_and(|part| part(tag, piece))
                        };
                        replica.synthesize_stream_parts(&mut take, &mut part, &mut finish)
                    } else {
                        replica.synthesize_stream(&mut take, &mut finish)
                    };
                    if spoken.is_err() {
                        // nothing more is taken, and what waits for a replica is refused: the group ends
                        let refused = hand.borrow_mut().fail();
                        for tag in refused {
                            (answer.borrow_mut().finish)(
                                tag,
                                Err(ServingRefusal::ExecutorRefused {
                                    subject: "a speech request",
                                    reason: "a replica of the speech model failed".to_owned(),
                                }),
                            );
                        }
                    }
                    spoken
                }) as Box<dyn FnOnce() -> ServingResult<()> + '_>
            })
            .collect();
        overlapping(bodies).into_iter().collect()
    }
}

/// What the replicas answer through: the loop's part and finish, one replica's call at a time.
struct Answer<'p, 'f> {
    part: Option<&'p mut dyn FnMut(usize, VoiceAnswer) -> bool>,
    finish: &'f mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
}

/// **The group's intake**: the loop's own, and what it handed each replica.
struct Hand<'i> {
    intake: &'i mut dyn FnMut(bool) -> Option<(OwnedVoiceRequest, usize)>,
    /// Whether the loop may still hand a request.
    open: bool,
    /// Whether a replica failed: nothing more is taken.
    failed: bool,
    /// The requests each replica took and has not finished.
    held: Vec<usize>,
    /// The requests handed to each replica that it has not taken yet.
    waiting: Vec<VecDeque<(OwnedVoiceRequest, usize)>>,
    /// Whether each replica waits for work, nothing in hand.
    idle: Vec<bool>,
}

impl Hand<'_> {
    /// **Replica `index`'s intake**: the next request handed to it, taking what arrived first; with `block` (nothing in
    /// its hand), waiting until there is one or the loop will hand no more.
    fn take(hand: &RefCell<Self>, index: usize, block: bool) -> Option<(OwnedVoiceRequest, usize)> {
        loop {
            {
                let mut this = hand.borrow_mut();
                this.arrived();
                if let Some(request) = this.waiting.get_mut(index).and_then(VecDeque::pop_front) {
                    this.mark(index, false);
                    if let Some(held) = this.held.get_mut(index) {
                        *held += 1;
                    }
                    return Some(request);
                }
                if !block || !this.open {
                    this.mark(index, false);
                    return None;
                }
                this.mark(index, true);
                // every replica waits and nothing is handed out: wait on the loop's intake itself (the others have
                // nothing to run meanwhile)
                if this.idle.iter().all(|idle| *idle) && this.waiting.iter().all(VecDeque::is_empty)
                {
                    match (this.intake)(true) {
                        Some(request) => this.hand_out(request),
                        None => this.open = false,
                    }
                    continue;
                }
            }
            // another replica is in its round: look again with the baton put down, so its host turn runs
            without_baton(|| std::thread::sleep(IDLE_LOOK));
        }
    }

    /// Marks replica `index` as waiting for work, nothing in hand, or not.
    fn mark(&mut self, index: usize, idle: bool) {
        if let Some(waits) = self.idle.get_mut(index) {
            *waits = idle;
        }
    }

    /// Hands out every request that arrived, without waiting.
    fn arrived(&mut self) {
        while self.open && !self.failed {
            match (self.intake)(false) {
                Some(request) => self.hand_out(request),
                None => break,
            }
        }
    }

    /// Hands `request` to the least-loaded replica: the fewest requests held, then the fewest waiting, then the first.
    fn hand_out(&mut self, request: (OwnedVoiceRequest, usize)) {
        let least = (0..self.held.len())
            .min_by_key(|replica| {
                (
                    self.held.get(*replica).copied().unwrap_or(usize::MAX),
                    self.waiting.get(*replica).map_or(usize::MAX, VecDeque::len),
                    *replica,
                )
            })
            .unwrap_or(0);
        if let Some(waiting) = self.waiting.get_mut(least) {
            waiting.push_back(request);
        }
    }

    /// Replica `index` finished a request it took.
    fn finished(&mut self, index: usize) {
        if let Some(held) = self.held.get_mut(index) {
            *held = held.saturating_sub(1);
        }
    }

    /// A replica failed: nothing more is taken, and the tags of every request still waiting for a replica are answered.
    fn fail(&mut self) -> Vec<usize> {
        self.failed = true;
        self.open = false;
        self.waiting
            .iter_mut()
            .flat_map(|waiting| waiting.drain(..).map(|(_, tag)| tag))
            .collect()
    }
}

impl<M: SpeechModel> SpeechModel for SpeechReplicas<M> {
    fn model(&self) -> &str {
        self.replicas.first().map_or("", SpeechModel::model)
    }

    fn reads_text(&self) -> bool {
        self.replicas.first().is_some_and(SpeechModel::reads_text)
    }

    fn voice_language(&self) -> Option<&str> {
        self.replicas.first().and_then(SpeechModel::voice_language)
    }

    /// Every replica's requests at once.
    fn voice_concurrency(&self) -> usize {
        self.replicas
            .iter()
            .map(SpeechModel::voice_concurrency)
            .sum::<usize>()
            .max(1)
    }

    fn synthesize(&mut self, request: &VoiceRequest<'_>) -> ServingResult<VoiceAnswer> {
        // one request alone is the first replica's
        match self.replicas.first_mut() {
            Some(replica) => replica.synthesize(request),
            None => Err(ServingRefusal::Speech {
                code: SpeechCode::ModelNotSpeech,
            }),
        }
    }

    fn synthesize_stream(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedVoiceRequest, usize)>,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<()> {
        self.speak(intake, None, finish)
    }

    fn synthesize_stream_parts(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedVoiceRequest, usize)>,
        part: &mut dyn FnMut(usize, VoiceAnswer) -> bool,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<()> {
        self.speak(intake, Some(part), finish)
    }

    fn transcribe(&mut self, _request: &SpeechRequest<'_>) -> ServingResult<SpeechAnswer> {
        Err(ServingRefusal::Speech {
            code: SpeechCode::ModelNotSpeech,
        })
    }
}

#[cfg(test)]
mod tests;
