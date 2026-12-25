// =============================================================================
// File: tests/pictures.rs
// Description: A request's pictures are read once, ahead of the loop where it is busy, and held under one bound until the
//              tower has them.
// Example: cargo test -p tenta-serving --features fixture pictures
// =============================================================================

use super::tower_windows::{PAD, PictureEncoder, PictureTemplate};
use super::{World, credential};
use crate::auth::PresentedCredential;
use crate::error::ServingResult;
use crate::fixture::{FixtureEncoder, FixtureTemplate, FixtureVerifier, MODEL, clock};
use crate::gather::{GatheredBytes, MAX_GATHERED_BYTES};
use crate::gathered_prompt::{PromptMaker, PromptMakers, make_ahead, read_pictures_ahead};
use crate::image_input::ImageReader;
use crate::pictures::PictureReader;
use crate::ports::{
    ChatTemplateRenderer, InstalledPorts, PromptEncoder, PromptText, PromptTurn, TurnImage,
};
use crate::reasoning::ReasoningSpan;
use crate::request::{ServingRequest, ServingTrace};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;
use std::time::Duration;
use tenta_core_types::ContentHash;
use tenta_tensor_processors::longest_edge_patches::LongestEdgeSpec;

/// A picture of the tensor processors' own, read and not included: this crate compiles nothing from outside its `src`.
fn picture(name: &str) -> Vec<u8> {
    let own = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tensor-processors/tests/fixtures/images/"
    );
    std::fs::read(format!("{own}{name}")).expect("the picture")
}

fn asking(pictures: &[&str]) -> ServingRequest {
    let mut turn = PromptTurn::of("user", "Witaj");
    let images = pictures.iter().map(|name| TurnImage {
        offset: 0,
        bytes: picture(name),
    });
    turn.images = images.collect();
    ServingRequest::generation(credential(), MODEL, vec![turn])
}

/// The two processors: Qwen3-VL's and one of NemoChonk Nano's kind.
fn readers() -> [ImageReader; 2] {
    let nano = LongestEdgeSpec {
        patch: 14,
        merge: 2,
        longest_edge: 1540,
        mean: [0.5; 3],
        std: [0.5; 3],
    };
    [ImageReader::QwenVl, ImageReader::LongestEdge(nano)]
}

fn bytes_of(reader: ImageReader, name: &str) -> u64 {
    let read = reader.prepare(&picture(name)).expect("a picture");
    (read.patches.len() * size_of::<f32>()) as u64
}

/// **A picture's room is known from its header**: the bytes counted before it is decoded are the bytes its patch rows take,
/// for either processor, upright and turned.
///
/// **Mutation.** Ignore the orientation in `ImageReader::patch_bytes`: the turned portrait's figure differs from its rows.
#[test]
fn a_pictures_room_is_known_from_its_header() {
    for reader in readers() {
        for name in [
            "crop.png",
            "crop.jpg",
            "crop-orientation8.png",
            "antietam.jpg",
            "tolstoy.png",
            "tolstoy-orientation6.jpg",
        ] {
            let told = reader.patch_bytes(&picture(name)).expect("a header");
            assert_eq!(told, bytes_of(reader, name), "{name} for {reader:?}");
        }
        assert!(reader.patch_bytes(b"no picture").is_err());
    }
}

/// **A request's pictures are read once, whoever asks and however often**, counted in the bound while the request or its
/// seat holds them and given back with the last.
///
/// **Mutations.** Do not keep them with the request: the second ask reads them again. Do not let go at the seating: the
/// bound stays taken for the request's whole life.
#[test]
fn a_requests_pictures_are_read_once_and_held_until_its_seat_lets_go() {
    for image in readers() {
        let reader = PictureReader::of(image);
        let request = asking(&["crop.png", "tolstoy.jpg"]);
        let first = reader
            .of_request(&request)
            .expect("read")
            .expect("pictures");
        let own: Vec<_> = ["crop.png", "tolstoy.jpg"]
            .iter()
            .map(|name| image.prepare(&picture(name)).expect("a picture"))
            .collect();
        assert_eq!(first.images, own, "in prompt order");
        let bytes = bytes_of(image, "crop.png") + bytes_of(image, "tolstoy.jpg");
        assert_eq!(reader.held(), bytes);
        let again = reader
            .of_request(&request)
            .expect("read")
            .expect("pictures");
        assert!(Arc::ptr_eq(&first, &again), "read twice");
        request.pictures_seated();
        drop(again);
        assert_eq!(reader.held(), bytes, "the seat still has them");
        drop(first);
        assert_eq!(reader.held(), 0);
        let text = asking(&[]);
        assert!(reader.of_request(&text).expect("read").is_none());
    }
}

/// **Pictures past the bound are the loop's**, read for its one preparation and kept by nothing.
#[test]
fn pictures_past_the_bound_are_read_by_the_loop_and_not_kept() {
    let reader = PictureReader::bounded(ImageReader::QwenVl, 1);
    let request = asking(&["crop.png"]);
    reader.read_ahead(&request, &AtomicBool::new(false));
    assert!(request.pictures().is_none());
    let read = reader.of_request(&request).expect("read");
    assert_eq!(read.expect("pictures").images.len(), 1);
    assert!(request.pictures().is_none());
    assert_eq!(reader.held(), 0);
}

/// **A gatherer waits for the pictures' room, and no longer than the door is open.**
///
/// **Mutation.** Leave the request where the bound is taken: it reaches the loop without its pictures and every decoding
/// client waits while they are read there.
#[test]
fn a_gatherer_waits_for_room() {
    let bytes = bytes_of(ImageReader::QwenVl, "crop.png");
    let reader = PictureReader::bounded(ImageReader::QwenVl, bytes);
    let (first, second, third) = (
        asking(&["crop.png"]),
        asking(&["crop.png"]),
        asking(&["crop.png"]),
    );
    let closing = AtomicBool::new(false);
    reader.read_ahead(&first, &closing);
    assert!(first.pictures().is_some());
    std::thread::scope(|scope| {
        let waiting = scope.spawn(|| reader.read_ahead(&second, &closing));
        std::thread::sleep(Duration::from_millis(20));
        assert!(second.pictures().is_none(), "past the bound");
        first.pictures_seated();
        waiting.join().expect("the gatherer");
    });
    assert!(second.pictures().is_some());
    assert_eq!(reader.held(), bytes);
    std::thread::scope(|scope| {
        let waiting = scope.spawn(|| reader.read_ahead(&third, &closing));
        closing.store(true, Ordering::SeqCst);
        waiting.join().expect("the gatherer");
    });
    assert!(third.pictures().is_none(), "read for a closed door");
}

/// **A stranger buys no decoding**, and neither does a request to a model without a tower; what a gatherer read is what the
/// loop takes.
///
/// **Mutation.** Read before the bearer is verified: the stranger's pictures are decoded.
#[test]
fn only_a_known_clients_pictures_are_read_ahead() {
    let maker = || {
        PromptMaker::new(
            Arc::new(FixtureTemplate::opening("assistant:")),
            Arc::new(FixtureEncoder::over(11)),
            Arc::new(FixtureVerifier::new()),
            ReasoningSpan::none(),
            false,
        )
    };
    let reader = PictureReader::of(ImageReader::QwenVl);
    let with = PromptMakers::of(vec![(MODEL.to_owned(), maker().reading(reader.clone()))]);
    let without = PromptMakers::of(vec![(MODEL.to_owned(), maker())]);
    let closing = AtomicBool::new(false);
    let known = asking(&["crop.png"]);
    read_pictures_ahead(&known, &without, &closing);
    assert!(known.pictures().is_none());
    read_pictures_ahead(&known, &with, &closing);
    let ahead = known.pictures().expect("read ahead").expect("pictures");
    let taken = reader.of_request(&known).expect("read").expect("pictures");
    assert!(Arc::ptr_eq(&ahead, &taken));
    let turns = known.turns().to_vec();
    let stranger =
        ServingRequest::generation(PresentedCredential::presented("wrong"), MODEL, turns);
    read_pictures_ahead(&stranger, &with, &closing);
    assert!(stranger.pictures().is_none());
}

/// **A broken picture is decoded once**: its header has room asked for it, its bytes refuse, and the loop gives the
/// gatherer's refusal, which is its own.
///
/// **Mutation.** Leave the request without the refusal: the loop decodes the picture again.
#[test]
fn a_broken_pictures_refusal_rides_with_its_request() {
    let reader = PictureReader::of(ImageReader::QwenVl);
    let broken = || {
        let mut request = asking(&["tolstoy.png"]).turns().to_vec();
        let bytes = &mut request[0].images[0].bytes;
        bytes.truncate(bytes.len() / 2);
        ServingRequest::generation(credential(), MODEL, request)
    };
    let request = broken();
    reader.read_ahead(&request, &AtomicBool::new(false));
    let met = request.pictures().expect("read ahead");
    let met = met.expect_err("half a picture was read");
    assert_eq!(reader.held(), 0);
    assert_eq!(reader.of_request(&request).expect_err("refused"), met);
    assert_eq!(reader.of_request(&broken()).expect_err("refused"), met);
}

/// The picture template and encoder, and the threads either ran on.
#[derive(Debug, Default)]
struct Noted(Mutex<Vec<ThreadId>>);

impl Noted {
    fn note(&self) {
        let mut on = self.0.lock().expect("the threads");
        on.push(std::thread::current().id());
    }

    fn here(&self) -> usize {
        let here = std::thread::current().id();
        let on = self.0.lock().expect("the threads");
        on.iter().filter(|on| **on == here).count()
    }
}

impl ChatTemplateRenderer for Noted {
    fn render(&self, turns: &[PromptTurn]) -> ServingResult<PromptText> {
        self.note();
        PictureTemplate.render(turns)
    }

    fn template_version(&self) -> ContentHash {
        PictureTemplate.template_version()
    }
}

impl PromptEncoder for Noted {
    fn encode(&self, prompt: &PromptText) -> ServingResult<Vec<u32>> {
        self.note();
        PictureEncoder.encode(prompt)
    }

    fn tokenizer_version(&self) -> ContentHash {
        PictureEncoder.tokenizer_version()
    }

    fn token_id_of(&self, spelling: &str) -> Option<u32> {
        PictureEncoder.token_id_of(spelling)
    }
}

/// **A prompt with pictures is made off the loop too**: rendered and encoded by the gatherer, the pictures' rows written
/// into it by the loop, token for token the prompt the loop makes, and the same again for a request put back to its queue.
///
/// **Mutations.** Leave a request with pictures to the loop: it renders here. Take the made tokens as they are: the pads
/// are one a picture.
#[test]
fn a_prompt_with_pictures_is_made_off_the_loop() {
    let reader = PictureReader::of(ImageReader::QwenVl);
    let (template, encoder) = (Arc::new(Noted::default()), Arc::new(Noted::default()));
    let maker = PromptMaker::new(
        Arc::clone(&template) as _,
        Arc::clone(&encoder) as _,
        Arc::new(FixtureVerifier::new()),
        ReasoningSpan::none(),
        true,
    );
    let makers = PromptMakers::of(vec![(MODEL.to_owned(), maker.reading(reader.clone()))]);
    let mut world = World::new();
    let entry = std::mem::replace(&mut world.entry, World::new().entry);
    world.entry = entry.reading_images(reader);
    let mut prepared = |request: &ServingRequest| {
        let ports = InstalledPorts {
            verifier: Some(&world.verifier),
            template: Some(template.as_ref()),
            encoder: Some(encoder.as_ref()),
            catalog: Some(&world.catalog),
        };
        let mut trace = ServingTrace::new();
        let audit = &mut world.audit;
        let made = world
            .entry
            .prepare(request, &ports, &clock(), audit, &mut trace, &|_| true)
            .expect("prepared");
        made.tokens().to_vec()
    };
    let names = ["crop.png", "tolstoy.png"];
    let ahead = std::thread::scope(|scope| {
        let gatherer = scope.spawn(|| {
            let budget = GatheredBytes::new(MAX_GATHERED_BYTES);
            let (request, _hold) = make_ahead(asking(&names), &makers, &budget);
            read_pictures_ahead(&request, &makers, &AtomicBool::new(false));
            request
        });
        gatherer.join().expect("the gatherer")
    });
    let made_off = prepared(&ahead);
    assert_eq!(template.here() + encoder.here(), 0, "made on the loop");
    assert_eq!(prepared(&ahead), made_off, "put back to its queue");
    assert_eq!(template.here() + encoder.here(), 0);
    let made_on = prepared(&asking(&names));
    assert_eq!((template.here(), encoder.here()), (1, 1));
    assert_eq!(made_off, made_on);
    let rows: usize = names
        .iter()
        .map(|name| {
            let read = ImageReader::QwenVl.prepare(&picture(name));
            read.expect("a picture").rows
        })
        .sum();
    assert_eq!(made_off.iter().filter(|token| **token == PAD).count(), rows);
}
