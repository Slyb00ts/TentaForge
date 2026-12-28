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
use crate::fixture::{AUTHORIZATION_HORIZON_SECONDS, MODEL, clock, configuration, tenant};
use crate::image_input::ImageReader;
use crate::pictures::PictureReader;
use crate::ports::{
    ChatTemplateRenderer, InstalledPorts, PromptEncoder, PromptText, PromptTurn, TurnImage,
};
use crate::quota::{TenantGovernor, TenantQuota};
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
pub(super) const PAD: u32 = 11;

/// `role:`, a mark a picture, the text and a line's end.
#[derive(Debug)]
pub(super) struct PictureTemplate;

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
pub(super) struct PictureEncoder;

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
        let world = ConcurrentWorld::over(steps.on_virtual_time()).expect("a world");
        Self::beside(world, tower, gap)
    }

    /// [`Self::over`] on a `world` of the caller's, its driver replaced by one that reads pictures.
    fn beside(mut world: ConcurrentWorld, tower: Tower, gap: Option<Duration>) -> Self {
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
        // 32 requests at once
        let quota = TenantQuota::of(64, 60, 32, 1 << 20, AUTHORIZATION_HORIZON_SECONDS);
        let quota = quota.expect("a quota");
        let entry = ServingEntry::new(
            AuthenticationGate::new().expect("a gate"),
            configuration().expect("a configuration"),
            TenantGovernor::new().with(tenant(), quota),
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

    /// The tower's pool cut to the rows of `pictures` pictures.
    fn holding(self, pictures: usize) -> Self {
        {
            let mut tower = self.tower.borrow_mut();
            let rows = tower.tower_rows.expect("a tower") as usize;
            tower.budget = Some(rows * pictures);
        }
        self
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

/// Steps for up to 32 requests of five tokens, each its own.
fn short_answers(seats: usize) -> ScriptedSteps {
    let script = |seat: usize| {
        let bits = (0..5).map(|bit| u32::from(seat >> bit & 1 == 1));
        bits.chain([SCRIPT_END_OF_SEQUENCE]).collect()
    };
    ScriptedSteps::new(Vec::new())
        .holding((0..seats).map(script).collect())
        .pausing_prefill(Duration::from_millis(5))
        .pausing_decode(Duration::from_millis(2))
}

/// **More requests with pictures than the tower's pool holds are all seated at once**, the pool never past its room, every
/// picture read once, and the answers those of a pool that holds them all: 32 requests on the GB10 had 15 seated and the
/// last waited outside for up to 26 s, `pool_short` in the log of the text model (2026-12-24).
///
/// **Mutation caught.** Promising the rows at the seating refuses the third request `KvPoolExhausted`; a window run without
/// asking for the room is refused by the tower.
#[test]
fn requests_with_more_pictures_than_the_tower_holds_are_all_seated() {
    const SEATS: usize = 32;
    let run = |holds: usize| {
        let gap = Some(Duration::from_millis(50));
        let mut pictures = Pictures::over(short_answers(SEATS), TOWER, gap).holding(holds);
        let room = pictures.tower.borrow().budget.expect("a budget");
        for seat in 0..SEATS {
            let seated = pictures.seat(&asking(1, 10 + seat));
            assert!(seated.is_ok(), "request {seat} of {SEATS}: {seated:?}");
        }
        while pictures.world.serving.in_flight() > 0 {
            pictures.world.advance().expect("a turn");
            assert!(pictures.promised() <= room);
        }
        let log = pictures.log.borrow();
        assert_eq!((log.windows.len(), log.given_up), (SEATS, 0));
        drop(log);
        assert_eq!(pictures.world.serving.take_failures().len(), 0);
        assert_eq!(pictures.promised(), 0, "the tower keeps rows for nobody");
        pictures.drain()
    };
    let roomy = run(SEATS);
    assert_eq!(roomy.len(), SEATS);
    for holds in [1, 2, 15] {
        assert_eq!(run(holds), roomy, "room for {holds} changed an answer");
    }
}

/// **A request of several pictures is not starved by a stream of small ones**: passed over [`PREFILL_STARVATION_SLICES`]
/// slices it stands first, and while it waits nobody behind it takes the rows that come back. Each arrival's prompt is
/// shorter than the one before it, so each would go first and find the one picture's room the last but one gave back.
///
/// **Mutation caught.** Asking for the next waiting seat's room after the first was answered short (no `tower_full`) reads
/// its pictures after every arrival's.
#[test]
fn a_request_of_several_pictures_is_not_starved_by_small_ones() {
    const SEATS: usize = 24;
    let mut pictures = Pictures::over(short_answers(SEATS), TOWER, None).holding(2);
    pictures.seat(&asking(1, 500)).expect("one picture");
    pictures.world.advance().expect("it is read");
    pictures
        .seat(&asking(2, 600))
        .expect("the large one, seat 1");
    for arrival in 2..SEATS {
        let words = 20 * (SEATS - arrival);
        pictures.seat(&asking(1, words)).expect("a small one");
        for _ in 0..2 {
            pictures.world.advance().expect("a turn");
        }
    }
    pictures.drain();
    let order: Vec<u32> = (pictures.log.borrow().windows.iter())
        .map(|window| window.0)
        .collect();
    assert_eq!(order.len(), SEATS + 1);
    let last = order.iter().rposition(|seat| *seat == 1).expect("seat 1");
    assert!(last <= PREFILL_STARVATION_SLICES + 3, "{order:?}");
}

/// **Pictures the tower's whole pool could never hold are refused by name**, at the seating where nobody else's stand in it
/// and at their turn beside others', whose answers they change nothing in.
///
/// **Mutation caught.** Waiting for room nobody holds never ends (`drain` runs out of turns).
#[test]
fn pictures_the_tower_never_holds_are_refused_by_name() {
    let mut pictures = Pictures::over(short_answers(2), TOWER, None).holding(2);
    let never = |refusal: &ServingRefusal| {
        let named = matches!(refusal, ServingRefusal::PicturesNeverFit { .. });
        assert!(named && refusal.http_status() == 400, "{refusal:?}");
    };
    never(&pictures.seat(&asking(3, 5)).expect_err("alone"));
    assert_eq!(pictures.promised(), 0);
    pictures.seat(&asking(1, 5)).expect("a picture");
    let beside = pictures.seat(&asking(3, 5)).expect("it waits its turn");
    assert_eq!(pictures.drain().len(), 1);
    let failures = pictures.world.serving.take_failures();
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].0, beside);
    never(&failures[0].1);
    assert_eq!(pictures.promised(), 0);
    assert_eq!(pictures.log.borrow().windows.len(), 1);
}

/// **A request that leaves while it waits for the tower's room leaves nothing behind**: the seat's next request, a text
/// one or one with a picture, is answered as on a fresh server, and the others go on.
///
/// **Mutation caught.** Leaving its wait in `images_waiting` takes the tower's rows for the seat's next request.
#[test]
fn a_request_that_leaves_while_it_waits_for_room_leaves_nothing() {
    for next in [asking(0, 20), asking(1, 20)] {
        let mut pictures = Pictures::over(short_answers(3), TOWER, None).holding(1);
        pictures.seat(&asking(1, 5)).expect("seat 0 has the room");
        let leaving = pictures.seat(&asking(1, 20)).expect("seat 1 waits");
        pictures.seat(&asking(1, 30)).expect("seat 2 waits");
        pictures.world.advance().expect("seat 0's picture");
        let gone = ServingRefusal::ExecutorRefused {
            subject: "a request",
            reason: "its client left".to_owned(),
        };
        let serving = &mut pictures.world.serving;
        assert!(
            serving
                .abandon(leaving, gone, &pictures.world.runtime)
                .expect("abandoned")
        );
        pictures.seat(&next).expect("the seat's next request");
        let answers = pictures.drain();
        let mut alone = Pictures::over(short_answers(3), TOWER, None);
        for request in [asking(1, 5), next, asking(1, 30)] {
            alone.seat(&request).expect("a seat for each");
        }
        let mut fresh = alone.drain();
        // the answers stand in the order of the requests, and seat 1's second one came after seat 2's
        fresh.swap(1, 2);
        assert_eq!(answers, fresh);
        assert_eq!(pictures.promised(), 0);
    }
}

/// **A wait for room ends with its request**: a lone request after it in the same seat holds the room of its own pictures.
///
/// **Mutation caught.** Leaving the wait behind promises the seat's next request the old one's rows, one picture's where it
/// has two.
#[test]
fn a_wait_for_room_ends_with_its_request() {
    let mut pictures = Pictures::over(short_answers(2), TOWER, None).holding(2);
    let rows = pictures.tower.borrow().tower_rows.expect("a tower") as usize;
    let first = pictures.seat(&asking(1, 5)).expect("seat 0");
    pictures.seat(&asking(1, 200)).expect("seat 1 waits");
    let gone = || ServingRefusal::ExecutorRefused {
        subject: "a request",
        reason: "its client left".to_owned(),
    };
    let leaves = |pictures: &mut Pictures, request| {
        let world = &mut pictures.world;
        let left = world.serving.abandon(request, gone(), &world.runtime);
        assert!(left.expect("abandoned"));
    };
    leaves(&mut pictures, first);
    let second = pictures.seat(&asking(1, 5)).expect("seat 0 again, waiting");
    leaves(&mut pictures, second);
    pictures.drain();
    pictures.seat(&asking(2, 5)).expect("two pictures, alone");
    pictures.world.advance().expect("its first window");
    assert_eq!(pictures.promised(), 2 * rows);
    assert_eq!(pictures.drain().len(), 1);
}

/// **A text request behind one that waits for the tower's room is seated and served at once**, though its prompt is the
/// longer: the next prompt step is its own, and it is answered before the waiting one's picture is read.
///
/// **Mutation caught.** Keeping the boundary for the seat that waits (`window_turn` answering a turn where no window is due)
/// writes no prompt beside it.
#[test]
fn a_text_request_behind_one_that_waits_for_room_is_served_at_once() {
    let mut pictures = Pictures::over(short_answers(3), TOWER, None).holding(1);
    pictures.seat(&asking(1, 300)).expect("seat 0 has the room");
    pictures.world.advance().expect("its picture");
    pictures.seat(&asking(1, 10)).expect("seat 1 waits");
    for _ in 0..PREFILL_STARVATION_SLICES + 1 {
        pictures.world.advance().expect("seat 0's prompt");
    }
    let from = pictures.ran();
    pictures.seat(&asking(0, 40)).expect("the text, seat 2");
    let answers = pictures.drain();
    assert_eq!(answers.len(), 3);
    let order = pictures.order(from);
    let first = order.iter().find(|step| step.1 != StepKind::Decode);
    assert_eq!(
        first.map(|step| (step.0, step.1)),
        Some((2, StepKind::Prefill))
    );
    let answered = places(&order, 2, StepKind::Decode);
    let windows = places(&order, 1, StepKind::Window);
    assert!(
        !windows.is_empty() && answered.last() < windows.first(),
        "{order:?}"
    );
}

/// **A request that leaves between its pictures gives the room of all of them back**, the one read and the one not: the
/// request that waited for it goes on, and both it and the seat's next one are answered as on a fresh server.
///
/// **Mutation caught.** Leaving the seat's promise in `release_images` keeps both pictures' rows for nobody.
#[test]
fn a_request_that_leaves_between_its_pictures_gives_all_their_room_back() {
    let mut pictures = Pictures::over(short_answers(2), TOWER, None).holding(2);
    let leaving = pictures.seat(&asking(2, 5)).expect("two pictures, seat 0");
    pictures.world.advance().expect("the first of them");
    pictures.seat(&asking(1, 20)).expect("seat 1 waits");
    assert_eq!(pictures.log.borrow().windows.len(), 1);
    let gone = ServingRefusal::ExecutorRefused {
        subject: "a request",
        reason: "its client left".to_owned(),
    };
    let world = &mut pictures.world;
    let left = world.serving.abandon(leaving, gone, &world.runtime);
    assert!(left.expect("abandoned"));
    assert_eq!(pictures.promised(), 0, "the tower keeps rows for nobody");
    pictures.world.advance().expect("seat 1's picture");
    let read: Vec<u32> = (pictures.log.borrow().windows.iter())
        .map(|window| window.0)
        .collect();
    assert_eq!(read, [0, 1], "the room that came back went to who waited");
    pictures.seat(&asking(2, 7)).expect("seat 0's next request");
    let answers = pictures.drain();
    let mut fresh = Pictures::over(short_answers(2), TOWER, None);
    fresh.seat(&asking(2, 7)).expect("seat 0");
    fresh.seat(&asking(1, 20)).expect("seat 1");
    let mut alone = fresh.drain();
    alone.swap(0, 1);
    assert_eq!(answers, alone);
    assert_eq!(pictures.promised(), 0);
}

/// **A lone prompt crosses as one chunk run beside a request that waits for the tower's room**, as it does alone: the one
/// that waits can do nothing before that prompt's end. Beside one whose picture has its room the chunks go one a word.
///
/// **Mutation caught.** Counting every seat seated beside the prompt runs none; not asking the tower at the seating
/// (`take_images`) runs none beside the longer of the two, whose turn to ask comes after the prompt.
#[test]
fn a_prompt_runs_its_chunks_beside_one_that_waits_for_room() {
    let run = |holds: usize, beside: Option<usize>| {
        let steps = short_answers(2).packing_prefill().running_chunks(None);
        let mut pictures = Pictures::over(steps, TOWER, None).holding(holds);
        pictures
            .world
            .serving
            .set_prefill_slice(Duration::from_secs(3600));
        pictures.world.serving.set_rules(&BackendRules {
            chunk_run: true,
            ..BackendRules::UNBATCHED
        });
        pictures.seat(&asking(1, 60)).expect("the prompt, seat 0");
        if let Some(words) = beside {
            pictures.seat(&asking(1, words)).expect("seat 1");
        }
        let answers = pictures.drain();
        let steps = pictures.world.steps.borrow();
        let own = |run: &&Vec<(u32, u64, usize, bool)>| run[0].0 == 0;
        let runs: Vec<_> = steps.chunk_run_calls.iter().filter(own).cloned().collect();
        (runs, answers[0].clone())
    };
    let alone = run(1, None);
    assert_eq!(alone.0.len(), 1, "{:?}", alone.0);
    assert!(alone.0[0].len() > 1, "{:?}", alone.0);
    // the one that waits is the longer, then the shorter
    for words in [80, 40] {
        assert_eq!(run(1, Some(words)), alone, "beside {words} words");
    }
    let (runs, answer) = run(2, Some(80));
    assert_eq!((runs.len(), &answer), (0, &alone.1), "{runs:?}");
}

/// **The decoders draft beside a picture being read whatever waits behind it for the tower's room**: a request with a long
/// prompt keeps every round beside it plain on a backend that cuts prompts by their layers, and one that waits for room
/// is not being written.
///
/// **Mutation caught.** Counting the waiting request's prompt among those being written leaves no round that drafts.
#[test]
fn the_decoders_draft_beside_a_long_prompt_that_waits_for_room() {
    use super::speculation_policy::{script, speculating_world};
    let drafted_beside_the_picture = |waiting: bool| {
        let steps = ScriptedSteps::new(Vec::new())
            .holding((0..4).map(|seat| script(seat, 60)).collect())
            .not_rewinding()
            .verifying()
            .drafting_per_seat(vec![99; 4])
            .pricing_rows(0.015)
            .pricing_rounds(0.2)
            .cutting_rounds(1)
            .pausing_prefill(Duration::from_millis(20))
            .pausing_decode(Duration::from_millis(2))
            .on_virtual_time()
            .packing_prefill()
            .cutting_passes(4);
        let gap = Some(Duration::from_millis(50));
        let world = speculating_world(steps, 4, 32, true);
        let mut pictures = Pictures::beside(world, TOWER, gap).holding(1);
        pictures.world.serving.set_rules(&BackendRules {
            decode_gap: gap,
            prompt_cut: Some(100),
            ..BackendRules::UNBATCHED
        });
        for _ in 0..2 {
            let request = generation().overriding(ConfigKey::MaxTokens, 32);
            pictures.seat(&request).expect("a decoding request");
        }
        for _ in 0..4 {
            pictures.world.advance().expect("the decoders step");
        }
        pictures.seat(&asking(1, 5)).expect("the picture, seat 2");
        if waiting {
            pictures.seat(&asking(1, 60)).expect("seat 3 waits");
        }
        let drafted = |pictures: &Pictures| {
            let steps = pictures.world.steps.borrow();
            let drafts = |pass: &&Vec<(u32, u64, Vec<u32>)>| pass.iter().any(|run| run.2.len() > 1);
            steps.verify_passes.iter().filter(drafts).count()
        };
        let before = drafted(&pictures);
        while pictures.log.borrow().windows.is_empty() {
            pictures.world.advance().expect("a segment or a round");
        }
        let beside = drafted(&pictures) - before;
        pictures.drain();
        beside
    };
    let alone = drafted_beside_the_picture(false);
    assert!(alone > 0, "the decoders draft beside the picture");
    assert_eq!(drafted_beside_the_picture(true), alone);
}

/// **A prompt whose pictures the tower still holds does not go out to host memory**: neither before its first chunk nor with the
/// rows read and text left to write, so its rows never stay behind for a seated one to wait for, and no backend is asked to bring
/// a seat back beside its windows. Once its first token is out it goes and comes back as any other.
///
/// **Mutation (run).** Leave `pictures_stand` out of `swap_out`: it goes out with the tower's rows promised.
#[test]
fn a_prompt_whose_pictures_stand_does_not_go_out() {
    use crate::ports::{FlowRuntime, SwapIn};
    let steps = || {
        ScriptedSteps::new(Vec::new())
            .holding(vec![vec![0; 96], vec![0; 96]])
            .declaring_minimum_chunk(1)
            .parking()
            .strictly()
    };
    let mut roomy = Pictures::over(steps(), TOWER, None);
    let asked = || asking(1, 400).overriding(ConfigKey::MaxTokens, 8);
    roomy.seat(&asked()).expect("the pictures");
    let whole = roomy.drain();

    let mut pictures = Pictures::over(steps(), TOWER, None);
    pictures.seat(&asked()).expect("the pictures");
    let slot = pictures.world.serving.in_flight_slots()[0].1;
    let held = |own: &Pictures| own.world.steps.borrow().held[slot.get() as usize];
    let goes = |own: &Pictures| {
        let positions = held(own) as u64;
        own.world.runtime.swap_out(slot, positions, true)
    };
    let mut beside_text = 0;
    for _ in 0..10_000 {
        let progress = pictures.world.serving.seat_progress();
        if progress[0].generated_tokens > 0 {
            break;
        }
        if progress[0].prefilling {
            assert!(!goes(&pictures).expect("no swap"), "at {}", held(&pictures));
            beside_text += usize::from(held(&pictures) > 0);
        }
        pictures.world.advance().expect("a turn");
    }
    assert!(beside_text > 0, "never seen with text left");
    assert_eq!(pictures.promised(), 0, "the rows are back");
    assert!(goes(&pictures).expect("a swap"), "its pictures are read");
    let back = pictures.world.runtime.swap_in(slot, 0).expect("back");
    assert_eq!(back, SwapIn::Restored);
    assert_eq!(pictures.drain(), whole);
}
