// =============================================================================
// File: tests/tower_windows.rs
// Description: A seated request's pictures are the first part of its prompt: read a window or a segment of one a round
//              boundary, decode rounds between them, one stopped window at a time, before any chunk of the prompt.
//              A scripted tower on the text executor's virtual clock, no card.
// Example: cargo test -p tenta-serving --features fixture tower_windows
// =============================================================================

//! The scripted tower runs a window in parts of one length and stops, as a backend does, before the part that would end
//! past the budget it was offered. Its segments stand in the text executor's own order of steps, on its clock, so every
//! test here reads one record of what ran and when.

use super::{
    ConcurrentWorld, SCRIPT_END_OF_SEQUENCE, ScriptedSteps, StepKind, TowerLog, credential,
    generation,
};
use crate::auth::AuthenticationGate;
use crate::concurrent::{BackendRules, ConcurrentServing, PREFILL_STARVATION_SLICES, Turn};
use crate::config::ConfigKey;
use crate::entry::ServingEntry;
use crate::error::{ServingRefusal, ServingResult};
use crate::fixture::{MODEL, clock, configuration, quota, tenant};
use crate::image_input::ImageReader;
use crate::pictures::PictureReader;
use crate::ports::{
    ChatTemplateRenderer, InstalledPorts, PromptEncoder, PromptText, PromptTurn, TurnImage,
};
use crate::quota::TenantGovernor;
use crate::request::ServingRequest;
use crate::transport::CollectingTransport;
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;
use tenta_core_types::{ContentHash, RequestId};

/// 120 by 104 pixels, a small picture of the tensor processors' own: read, not included, because this crate compiles nothing
/// from outside its own `src`.
fn picture() -> Vec<u8> {
    std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tensor-processors/tests/fixtures/images/crop.png"
    ))
    .expect("the picture")
}

/// The byte the template marks a picture with, and the id the encoder reads there: no other byte is encoded to it.
const MARK: char = '\u{1}';
const PAD: u32 = 11;

/// `role:`, a mark a picture, the text and a line's end.
#[derive(Debug)]
struct PictureTemplate;

impl ChatTemplateRenderer for PictureTemplate {
    fn render(&self, turns: &[PromptTurn]) -> ServingResult<PromptText> {
        let mut rendered = PromptText::new();
        for turn in turns {
            rendered.push_markup(&turn.role);
            rendered.push_markup(":");
            for _ in &turn.images {
                rendered.push_markup(&MARK.to_string());
            }
            rendered.push_content(&turn.content);
            rendered.push_markup("\n");
        }
        Ok(rendered)
    }

    fn template_version(&self) -> ContentHash {
        crate::fixture::digest("fixture-template-version", 5)
    }
}

/// A token a byte, and the pad at a picture's mark.
#[derive(Debug)]
struct PictureEncoder;

impl PromptEncoder for PictureEncoder {
    fn encode(&self, prompt: &PromptText) -> ServingResult<Vec<u32>> {
        let id = |byte| match char::from(byte) {
            MARK => PAD,
            _ => u32::from(byte) % PAD,
        };
        Ok(prompt.as_str().bytes().map(id).collect())
    }

    fn tokenizer_version(&self) -> ContentHash {
        crate::fixture::digest("fixture-tokenizer-version", 6)
    }

    fn token_id_of(&self, spelling: &str) -> Option<u32> {
        (spelling == ImageReader::QwenVl.pad()).then_some(PAD)
    }
}

/// How long the scripted tower takes.
#[derive(Clone, Copy)]
struct Tower {
    /// The parts of one window, and what each takes.
    parts: usize,
    part: Duration,
    /// The rows it answers a window beyond the picture's own, zero for a tower that is right.
    rows_off: u64,
}

const TOWER: Tower = Tower {
    parts: 10,
    part: Duration::from_millis(20),
    rows_off: 0,
};

/// A text executor with a scripted tower beside it.
struct Pictures {
    world: ConcurrentWorld,
    tower: Rc<RefCell<ScriptedSteps>>,
    log: Rc<RefCell<TowerLog>>,
}

impl Pictures {
    /// `steps` on virtual time with `tower` attached, a slice of one chunk, decoders held no longer than `gap`.
    fn over(steps: ScriptedSteps, tower: Tower, gap: Option<Duration>) -> Self {
        let mut world = ConcurrentWorld::over(steps.on_virtual_time()).expect("a world");
        let rows = ImageReader::QwenVl
            .prepare(&picture())
            .expect("the picture is read")
            .rows as u64;
        let seats = world.steps.borrow().scripts.len().max(2);
        let mut reads = ScriptedSteps::new(Vec::new())
            .holding(vec![Vec::new(); seats])
            .budgeted(1 << 20);
        reads.tower_named = Some(crate::execute::ModelBinding {
            model: tenta_device::plugin::repr::ModelHandle::NULL,
            workspace: tenta_device::plugin::repr::WorkspaceHandle::NULL,
            device_incarnation: 7,
        });
        reads.tower_rows = Some(rows + tower.rows_off);
        reads.tower_parts = Some((tower.parts, tower.part));
        reads.tower_beside = Some(Rc::clone(&world.steps));
        let log = Rc::clone(&reads.tower_log);
        let tower = Rc::new(RefCell::new(reads));
        world.runtime = world
            .runtime
            .with_tower(Rc::clone(&tower) as crate::execute::SharedExecutor)
            .expect("a tower that names its workspace");
        let entry = ServingEntry::new(
            AuthenticationGate::new().expect("a gate"),
            configuration().expect("a configuration"),
            TenantGovernor::new().with(tenant(), quota().expect("a quota")),
        )
        .reading_images(PictureReader::of(ImageReader::QwenVl));
        world.serving = ConcurrentServing::over(entry, &world.runtime).expect("a driver");
        world.serving.set_prefill_slice(Duration::ZERO);
        world.serving.set_rules(&BackendRules {
            decode_gap: gap,
            ..BackendRules::UNBATCHED
        });
        Self { world, tower, log }
    }

    fn seat(&mut self, request: &ServingRequest) -> ServingResult<RequestId> {
        let ports = InstalledPorts {
            verifier: Some(&self.world.verifier),
            template: Some(&PictureTemplate),
            encoder: Some(&PictureEncoder),
            catalog: Some(&self.world.catalog),
        };
        self.world.serving.seat(
            request,
            &ports,
            &mut self.world.runtime,
            &clock(),
            &mut self.world.audit,
            Box::new(CollectingTransport::new()),
        )
    }

    /// Turns until every seat is answered; the answers' tokens in the order the requests were seated.
    fn drain(&mut self) -> Vec<Vec<u32>> {
        for _ in 0..10_000 {
            let turn = self.world.advance().expect("a turn");
            if turn == Turn::Idle || self.world.serving.in_flight() == 0 {
                break;
            }
        }
        assert_eq!(self.world.serving.in_flight(), 0, "the seats never drained");
        let mut answers = self.world.serving.take_answers();
        answers.sort_by_key(|answer| answer.request().get());
        answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect()
    }

    /// Every step from the `from`-th on, with when it ended.
    fn order(&self, from: usize) -> Vec<(u32, StepKind, Duration)> {
        let steps = self.world.steps.borrow();
        let ended = steps.order.iter().zip(&steps.order_times).skip(from);
        ended
            .map(|((seat, kind), at)| (*seat, *kind, *at))
            .collect()
    }

    fn ran(&self) -> usize {
        self.world.steps.borrow().order.len()
    }

    /// The rows the tower's pool has promised to seats.
    fn promised(&self) -> usize {
        self.tower.borrow().promised.iter().sum()
    }
}

/// A user turn of `words` words with `pictures` pictures before them.
fn asking(pictures: usize, words: usize) -> ServingRequest {
    let mut turn = PromptTurn::of("user", &"Witaj ".repeat(words));
    turn.images = (0..pictures)
        .map(|_| TurnImage {
            offset: 0,
            bytes: picture(),
        })
        .collect();
    ServingRequest::generation(credential(), MODEL, vec![turn])
}

/// The places in `order` of `seat`'s steps of `kind`.
fn places(order: &[(u32, StepKind, Duration)], seat: u32, kind: StepKind) -> Vec<usize> {
    let of = |step: &(u32, StepKind, Duration)| (step.0, step.1) == (seat, kind);
    (0..order.len()).filter(|at| of(&order[*at])).collect()
}

/// **Two pictures of a request seated beside a decoder are read whole before its prompt's first chunk, the decoder steps
/// between two segments and never waits past its gap, and the answers are those of windows run whole** (ABI 91): two
/// windows of 200 ms beside 2 ms decode steps under a 50 ms gap.
///
/// **Mutation caught.** Offering the window no budget holds the decoder 200 ms; not yielding a round where the gap is spent
/// (`gap_yielded`) runs two segments back to back; a pending chunk named while a picture is left puts a prefill between
/// two windows.
#[test]
fn a_picture_is_read_in_segments_with_decode_rounds_between_before_its_prompt() {
    let gap = Duration::from_millis(50);
    let run = |tower: Tower, gap: Option<Duration>| {
        let steps = ScriptedSteps::new(Vec::new())
            .holding(vec![vec![0; 96], vec![1, 0, 1, SCRIPT_END_OF_SEQUENCE]])
            .pausing_prefill(Duration::from_millis(5))
            .pausing_decode(Duration::from_millis(2));
        let mut pictures = Pictures::over(steps, tower, gap);
        pictures
            .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
            .expect("the decoder, seat 0");
        for _ in 0..8 {
            pictures.world.advance().expect("seat 0 steps");
        }
        let from = pictures.ran();
        pictures.seat(&asking(2, 60)).expect("the pictures, seat 1");
        assert_eq!(pictures.ran(), from, "seating ran a window or a chunk");
        let answers = pictures.drain();
        let log = pictures.log.borrow();
        assert_eq!(log.windows.len(), 2, "each picture is read once");
        assert_eq!(log.given_up, 0);
        (pictures.order(from), answers, log.offered.clone())
    };
    let whole = Tower {
        parts: 1,
        part: Duration::from_millis(200),
        rows_off: 0,
    };
    let (whole_order, whole_answers, _) = run(whole, None);
    let (order, answers, offered) = run(TOWER, Some(gap));
    assert_eq!(answers, whole_answers, "a stop changed an answer");
    let windows = places(&order, 1, StepKind::Window);
    let chunks = places(&order, 1, StepKind::Prefill);
    assert_eq!(places(&whole_order, 1, StepKind::Window).len(), 2);
    assert!(windows.len() >= 8, "two windows of ten parts: {windows:?}");
    assert!(
        windows.last() < chunks.first(),
        "a chunk of the prompt before its last picture: {order:?}"
    );
    let decodes = places(&order, 0, StepKind::Decode);
    for pair in windows.windows(2) {
        assert!(
            decodes.iter().any(|at| (pair[0]..pair[1]).contains(at)),
            "two segments with no decode round between them: {order:?}"
        );
    }
    let first_window = order[windows[0]].2;
    let last_window = order[*windows.last().expect("a window")].2;
    for pair in decodes.windows(2) {
        let (before, after) = (order[pair[0]].2, order[pair[1]].2);
        if after > first_window && before < last_window {
            assert!(after - before <= gap, "a gap of {:?}", after - before);
        }
    }
    assert!(
        offered.iter().all(|budget| (1..=50).contains(budget)),
        "a budget that is not what the gap leaves: {offered:?}"
    );
}

/// **A picture begins in a whole gap**: a request admitted when half the decoders' gap is spent has a decode round run before
/// its first segment, which no budget makes shorter than one part, and the decoder waits no longer than its gap.
///
/// **Mutation caught.** Beginning at once in what is left (`yields_a_beginning` answering no) holds the decoder 65 ms.
#[test]
fn a_picture_begins_in_a_whole_gap() {
    let gap = Duration::from_millis(50);
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 96], vec![1, 0, 1, SCRIPT_END_OF_SEQUENCE]])
        .pausing_prefill(Duration::from_millis(5))
        .pausing_decode(Duration::from_millis(2));
    let coarse = Tower {
        parts: 5,
        part: Duration::from_millis(40),
        rows_off: 0,
    };
    let mut pictures = Pictures::over(steps, coarse, Some(gap));
    pictures
        .seat(&generation().overriding(ConfigKey::MaxTokens, 32))
        .expect("the decoder, seat 0");
    for _ in 0..8 {
        pictures.world.advance().expect("seat 0 steps");
    }
    let from = pictures.ran();
    pictures.seat(&asking(1, 20)).expect("the picture, seat 1");
    // what the loop spends on the admission
    pictures
        .world
        .steps
        .borrow()
        .spend(Duration::from_millis(23));
    pictures.drain();
    let order = pictures.order(from);
    let decodes = places(&order, 0, StepKind::Decode);
    let windows = places(&order, 1, StepKind::Window);
    assert!(
        decodes.first() < windows.first(),
        "the window began in a gap half spent: {order:?}"
    );
    for pair in decodes.windows(2) {
        let (before, after) = (order[pair[0]].2, order[pair[1]].2);
        assert!(after - before <= gap, "a gap of {:?}", after - before);
    }
}

/// **With nobody decoding a picture runs in long segments, so a request that arrives meanwhile is seated and goes first**:
/// a window of two seconds, a short text request after its first segment.
///
/// **Mutation caught.** A budget of zero there runs the whole window in one turn, and the text request waits it out.
#[test]
fn a_request_that_arrives_while_a_lone_picture_is_read_is_answered_before_it_ends() {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![
            vec![1, SCRIPT_END_OF_SEQUENCE],
            vec![0, SCRIPT_END_OF_SEQUENCE],
        ])
        .pausing_prefill(Duration::from_millis(5))
        .pausing_decode(Duration::from_millis(2));
    let slow = Tower {
        parts: 40,
        part: Duration::from_millis(50),
        rows_off: 0,
    };
    let mut pictures = Pictures::over(steps, slow, Some(Duration::from_millis(125)));
    pictures.seat(&asking(1, 400)).expect("the picture, seat 0");
    let turn = pictures.world.advance().expect("a turn");
    assert!(matches!(turn, Turn::Prefilled { .. }), "{turn:?}");
    let lone = tenta_schedule::planner::LONE_WINDOW_BUDGET_MS;
    assert_eq!(pictures.log.borrow().offered, vec![lone]);
    let spent = pictures.world.steps.borrow().virtual_elapsed();
    assert!(spent <= Duration::from_millis(u64::from(lone)), "{spent:?}");
    pictures
        .seat(&generation())
        .expect("the text request, seat 1");
    let answers = pictures.drain();
    assert_eq!(answers.len(), 2);
    let order = pictures.order(0);
    let answered = places(&order, 1, StepKind::Decode);
    let windows = places(&order, 0, StepKind::Window);
    assert!(
        answered.last() < windows.last(),
        "the text request waited for the whole picture: {order:?}"
    );
    assert_eq!(pictures.log.borrow().given_up, 0);
}

/// **A request that leaves between two segments gives the tower's rows back, and the seat's next picture is read from its
/// beginning**, with the answer a fresh server gives it.
///
/// **Mutation caught.** Leaving the seat without `release_images` keeps the promise; a tower whose drop keeps the walk
/// goes on with the old window.
#[test]
fn a_request_that_leaves_between_two_segments_leaves_nothing_in_the_tower() {
    let steps = || {
        ScriptedSteps::new(vec![1, 0, 1, 0, SCRIPT_END_OF_SEQUENCE])
            .pausing_prefill(Duration::from_millis(5))
    };
    let slow = Tower {
        parts: 40,
        part: Duration::from_millis(50),
        rows_off: 0,
    };
    let mut fresh = Pictures::over(steps(), slow, None);
    fresh.seat(&asking(1, 20)).expect("a picture");
    let alone = fresh.drain();
    let mut pictures = Pictures::over(steps(), slow, None);
    let leaving = pictures.seat(&asking(2, 20)).expect("two pictures");
    pictures.world.advance().expect("one segment");
    assert_eq!(pictures.log.borrow().offered.len(), 1);
    assert!(
        pictures.promised() > 0,
        "the rows are promised at the seating"
    );
    let gone = ServingRefusal::ExecutorRefused {
        subject: "a request",
        reason: "its client left".to_owned(),
    };
    assert!(
        pictures
            .world
            .serving
            .abandon(leaving, gone, &pictures.world.runtime)
            .expect("abandoned")
    );
    assert_eq!(pictures.promised(), 0, "the tower keeps rows for nobody");
    assert!(pictures.log.borrow().windows.is_empty(), "no window ended");
    let from = pictures.ran();
    pictures
        .seat(&asking(1, 20))
        .expect("the seat's next request");
    assert_eq!(pictures.drain(), alone);
    let of = |run: &Pictures, from| places(&run.order(from), 0, StepKind::Window).len();
    assert_eq!(
        of(&pictures, from),
        of(&fresh, 0),
        "the next picture went on with a window that was not its own"
    );
    assert_eq!(pictures.promised(), 0);
}

/// **A request the key/value pool turns away has run no window**: it waits for the pool's blocks, not after 200 ms of the
/// card's time, and the tower's rows go back.
///
/// **Mutation caught.** Encoding the pictures at the admission, before the pool is asked, logs a window here.
#[test]
fn a_request_the_pool_turns_away_ran_no_window() {
    let steps = ScriptedSteps::new(Vec::new())
        .holding(vec![vec![0; 24], vec![1, 0]])
        .budgeted(600);
    let mut pictures = Pictures::over(steps, TOWER, None);
    pictures.seat(&asking(0, 60)).expect("the first request");
    let refused = pictures
        .seat(&asking(1, 60))
        .expect_err("no room for a second");
    assert!(
        matches!(refused, ServingRefusal::KvPoolExhausted { .. }),
        "{refused:?}"
    );
    assert!(pictures.log.borrow().offered.is_empty(), "a window ran");
    assert_eq!(pictures.promised(), 0, "the tower keeps rows for nobody");
    pictures.drain();
}

/// **Two requests with pictures and a long text prompt share the slices**: the text prompt is passed over no more than
/// [`PREFILL_STARVATION_SLICES`] slices in a row (and the slice of another seat passed over as long), a window the tower stopped in is ended before the other request's
/// begins, so nothing the tower ran is given up, and each answer is the request's own alone.
///
/// **Mutation caught.** Choosing the order's first picture instead of the stopped one gives a walk up; leaving a segment
/// out of the passed-over count starves the text prompt behind both pictures.
#[test]
fn two_picture_requests_and_a_text_prompt_share_the_slices() {
    const END: u32 = SCRIPT_END_OF_SEQUENCE;
    let scripts = || vec![vec![0, 0, 0, END], vec![1, 0, 1, END], vec![1, 1, 0, END]];
    let steps = || {
        ScriptedSteps::new(Vec::new())
            .holding(scripts())
            .pausing_prefill(Duration::from_millis(5))
            .pausing_decode(Duration::from_millis(2))
    };
    let slow = Tower {
        parts: 60,
        part: Duration::from_millis(50),
        rows_off: 0,
    };
    let gap = Some(Duration::from_millis(125));
    let requests = [asking(0, 400), asking(2, 60), asking(1, 50)];
    let mut pictures = Pictures::over(steps(), slow, gap);
    for request in &requests {
        pictures.seat(request).expect("a seat for each");
    }
    let together = pictures.drain();
    let order = pictures.order(0);
    assert_eq!(pictures.log.borrow().windows.len(), 3);
    assert_eq!(pictures.log.borrow().given_up, 0, "{order:?}");
    let slices: Vec<u32> = order
        .iter()
        .filter(|step| step.1 != StepKind::Decode)
        .map(|step| step.0)
        .collect();
    let last = slices.iter().rposition(|seat| *seat == 0);
    let longest = slices[..last.expect("the text prompt is written")]
        .split(|seat| *seat == 0)
        .map(<[u32]>::len)
        .max();
    // one more where the other passed-over seat stands before it
    assert!(
        longest <= Some(PREFILL_STARVATION_SLICES + 1),
        "the text prompt was passed over {longest:?} slices in a row: {slices:?}"
    );
    for (seat, request) in requests.iter().enumerate() {
        let script = scripts().swap_remove(seat);
        let steps = ScriptedSteps::new(script);
        let mut alone = Pictures::over(steps, slow, gap);
        alone.seat(request).expect("a lone seat");
        assert_eq!(alone.drain(), vec![together[seat].clone()], "seat {seat}");
    }
}

/// **A window the tower refuses ends its own request alone**: the decoder beside it runs on to its answer.
///
/// **Mutation caught.** Returning the refusal out of the turn ends the driver's loop for every request.
#[test]
fn a_refused_window_ends_its_request_alone() {
    let steps = ScriptedSteps::new(Vec::new()).holding(vec![vec![0; 6], vec![1, 0]]);
    let wrong = Tower {
        rows_off: 1,
        ..TOWER
    };
    let mut pictures = Pictures::over(steps, wrong, Some(Duration::from_millis(50)));
    pictures.seat(&generation()).expect("the decoder");
    pictures.world.advance().expect("it steps");
    let refused = pictures.seat(&asking(1, 20)).expect("the picture");
    let answers = pictures.drain();
    assert_eq!(answers.len(), 1, "the decoder answers");
    let failures = pictures.world.serving.take_failures();
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].0, refused);
    assert_eq!(pictures.promised(), 0);
}
