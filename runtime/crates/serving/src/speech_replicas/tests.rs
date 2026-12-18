use super::*;
use std::cell::RefCell;
use std::rc::Rc;

/// A replica that speaks a round a pass: it takes what was handed to it, then finishes one request a round (a round's
/// device time put down as a crossing puts it down), and records which replica finished which tag.
struct Fake {
    replica: usize,
    spoken: Spoken,
    /// Fails once it took this many requests.
    fails_after: Option<usize>,
}

impl SpeechModel for Fake {
    fn model(&self) -> &str {
        "voxcpm2"
    }

    fn reads_text(&self) -> bool {
        true
    }

    fn voice_concurrency(&self) -> usize {
        4
    }

    fn synthesize_stream(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedVoiceRequest, usize)>,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<()> {
        let mut live: VecDeque<usize> = VecDeque::new();
        let mut taken = 0;
        loop {
            while let Some((_, tag)) = intake(live.is_empty()) {
                live.push_back(tag);
                taken += 1;
                if self.fails_after.is_some_and(|after| taken >= after) {
                    return Err(ServingRefusal::ExecutorRefused {
                        subject: "a test replica",
                        reason: "failed".to_owned(),
                    });
                }
            }
            let Some(tag) = live.pop_front() else {
                return Ok(());
            };
            without_baton(|| std::thread::sleep(Duration::from_millis(2)));
            self.spoken.borrow_mut().push((self.replica, tag));
            finish(
                tag,
                Err(ServingRefusal::Speech {
                    code: SpeechCode::ModelNotSpeech,
                }),
            );
        }
    }

    fn transcribe(&mut self, _request: &SpeechRequest<'_>) -> ServingResult<SpeechAnswer> {
        Err(ServingRefusal::Speech {
            code: SpeechCode::ModelNotSpeech,
        })
    }
}

fn request() -> OwnedVoiceRequest {
    OwnedVoiceRequest {
        input: "Dzień dobry.".to_owned(),
        phonemes: None,
        speed: None,
        raw_pcm: false,
        seed: None,
        voice: None,
        language: None,
        steps: None,
        reference: None,
        stream: false,
    }
}

/// Which replica finished which tag, in order.
type Spoken = Rc<RefCell<Vec<(usize, usize)>>>;

fn group(fails: [Option<usize>; 2]) -> (SpeechReplicas<Fake>, Spoken) {
    let spoken = Rc::new(RefCell::new(Vec::new()));
    let replicas = fails
        .iter()
        .enumerate()
        .map(|(replica, fails_after)| Fake {
            replica,
            spoken: Rc::clone(&spoken),
            fails_after: *fails_after,
        })
        .collect();
    (SpeechReplicas::new(replicas).expect("a group"), spoken)
}

/// **Requests that arrive together are handed to the least-loaded replica and finished there, each once**: six
/// requests over two replicas are three a replica, every tag finished once by the replica that took it.
///
/// **Mutation.** Hand every request to the first replica (`least` always 0): the second replica finishes none.
#[test]
fn requests_go_to_the_least_loaded_replica_and_end_there() {
    let (mut group, spoken) = group([None, None]);
    assert_eq!(group.voice_concurrency(), 8);
    let mut arrivals: VecDeque<usize> = (0..6).collect();
    let finished = RefCell::new(Vec::new());
    group
        .synthesize_stream(
            &mut |_| arrivals.pop_front().map(|tag| (request(), tag)),
            &mut |tag, _| finished.borrow_mut().push(tag),
        )
        .expect("the group speaks");
    let mut tags = finished.into_inner();
    tags.sort_unstable();
    assert_eq!(tags, (0..6).collect::<Vec<_>>());
    let spoken = spoken.borrow();
    for replica in 0..2 {
        assert_eq!(spoken.iter().filter(|(by, _)| *by == replica).count(), 3);
    }
}

/// **A replica that fails ends the group**: what waits for a replica is refused, the other replica finishes what it
/// holds, every tag is finished once and the group answers the failure.
///
/// **Mutation.** Leave `fail` refusing nothing: the requests handed to the failed replica are never finished.
#[test]
fn a_failed_replica_ends_the_group_and_every_request_is_answered_once() {
    let (mut group, _) = group([Some(2), None]);
    let mut arrivals: VecDeque<usize> = (0..8).collect();
    let finished = RefCell::new(Vec::new());
    let answer = group.synthesize_stream(
        &mut |_| arrivals.pop_front().map(|tag| (request(), tag)),
        &mut |tag, _| finished.borrow_mut().push(tag),
    );
    assert!(answer.is_err());
    let mut tags = finished.into_inner();
    tags.sort_unstable();
    let answered = tags.len();
    tags.dedup();
    // the failed replica's two taken requests were its own to answer; every other tag is answered, once
    assert_eq!((answered, tags.len()), (6, 6), "{tags:?}");
}

/// **Replicas of different models are refused** at the group's building.
#[test]
fn replicas_of_one_name_only() {
    assert!(SpeechReplicas::<Fake>::new(Vec::new()).is_err());
}
