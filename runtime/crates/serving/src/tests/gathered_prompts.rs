// =============================================================================
// File: tests/gathered_prompts.rs
// Description: A generation prompt made by its gatherer off the serving loop: the same tokens the loop makes, taken
//              only from the ports that made it, and every refusal in the order the loop gives it.
// Example: cargo test -p tenta-serving --features fixture gathered_prompts
// =============================================================================

//! The claim of the ADR-0034 amendment of 2026-12-05 is that moving steps 4 and 5 to the gatherer changes no
//! byte a client sees. Every test here compares a request read with prompt makers against the same bytes read
//! without any (the loop's road, as it was), through the entry's own preparation and serving, and counts the
//! encodes each thread made.

use super::World;
use crate::entry::ServingOutcome;
use crate::error::{ServingRefusal, ServingResult};
use crate::fixture::{FixtureEncoder, FixtureTemplate, FixtureVerifier, MODEL, SECRET, clock};
use crate::gather::{GatherLimits, GatheredBytes, MAX_GATHERED_BYTES};
use crate::gathered_prompt::{PromptMaker, PromptMakers, SharedEncoder, SharedTemplate};
use crate::http::HttpLimits;
use crate::keepalive::{Doorway, KeepAliveLimits};
use crate::ports::{ChatTemplateRenderer, InstalledPorts, PromptEncoder, PromptText, PromptTurn};
use crate::reasoning::ReasoningSpan;
use crate::request::{ServingRequest, ServingTrace};
use crate::server::{Arrived, HttpServer};
use crate::template::ModelDeclaredTemplate;
use crate::transport::CollectingTransport;
use std::io::Write;
use std::net::TcpStream;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::ThreadId;
use std::time::Duration;
use tenta_core_types::ContentHash;

/// The fixture encoder, saying on which thread each encode ran, and refusing a prompt longer than `longest` bytes as
/// a tokenizer refuses one past its bounds.
#[derive(Debug)]
struct Watched {
    inner: FixtureEncoder,
    longest: usize,
    on: Mutex<Vec<ThreadId>>,
}

impl Watched {
    fn over(vocabulary: u32, longest: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: FixtureEncoder::over(vocabulary),
            longest,
            on: Mutex::new(Vec::new()),
        })
    }

    fn encodes(&self) -> usize {
        self.on.lock().unwrap_or_else(PoisonError::into_inner).len()
    }

    fn encodes_on(&self, thread: ThreadId) -> usize {
        self.on
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|on| **on == thread)
            .count()
    }
}

impl PromptEncoder for Watched {
    fn encode(&self, prompt: &PromptText) -> ServingResult<Vec<u32>> {
        self.on
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(std::thread::current().id());
        if prompt.as_str().len() > self.longest {
            return Err(tenta_tokenizer::TokenizerError::LimitExceeded {
                what: "prompt bytes",
                limit: u64::try_from(self.longest).unwrap_or(u64::MAX),
                observed: u64::try_from(prompt.as_str().len()).unwrap_or(u64::MAX),
            }
            .into());
        }
        self.inner.encode(prompt)
    }

    fn tokenizer_version(&self) -> ContentHash {
        self.inner.tokenizer_version()
    }

    fn tokens_ending_within(&self, tokens: &[u32], rendered: &str, bytes: usize) -> Option<usize> {
        self.inner.tokens_ending_within(tokens, rendered, bytes)
    }
}

/// One composition's steps 4 and 5, held as a server holds them: shared, so a maker and the loop's ports read the
/// very objects.
struct Ports {
    template: SharedTemplate,
    encoder: Arc<Watched>,
}

impl Ports {
    fn of(template: impl ChatTemplateRenderer + Send + Sync + 'static, vocabulary: u32) -> Self {
        Self::refusing_past(template, vocabulary, usize::MAX)
    }

    /// The same, its encoder refusing a prompt longer than `longest` bytes.
    fn refusing_past(
        template: impl ChatTemplateRenderer + Send + Sync + 'static,
        vocabulary: u32,
        longest: usize,
    ) -> Self {
        Self {
            template: Arc::new(template),
            encoder: Watched::over(vocabulary, longest),
        }
    }

    fn shared_encoder(&self) -> SharedEncoder {
        Arc::clone(&self.encoder) as SharedEncoder
    }

    /// The maker of these ports, verifying the fixture's credential, measuring a stable prefix.
    fn maker(&self, reasoning: ReasoningSpan) -> PromptMaker {
        self.maker_measuring(reasoning, true)
    }

    /// The same, measuring a stable prefix only where `measures`.
    fn maker_measuring(&self, reasoning: ReasoningSpan, measures: bool) -> PromptMaker {
        PromptMaker::new(
            Arc::clone(&self.template),
            self.shared_encoder(),
            Arc::new(FixtureVerifier::new()),
            reasoning,
            measures,
        )
    }

    /// The ports a loop installs over these: what the router and the entry compare a gathered prompt's maker
    /// against.
    fn installed(&self) -> InstalledPorts<'_> {
        InstalledPorts {
            verifier: None,
            template: Some(self.template.as_ref()),
            encoder: Some(self.encoder.as_ref()),
            catalog: None,
        }
    }
}

/// The two JSON roads a generation request arrives on.
#[derive(Clone, Copy, Debug)]
enum Road {
    Native,
    ChatCompletions,
}

impl Road {
    const BOTH: [Self; 2] = [Self::Native, Self::ChatCompletions];

    /// The bytes a client sends for `messages` (a JSON array's text) to `model` with `secret`.
    fn bytes(self, secret: &str, model: &str, messages: &str, extra: &str) -> Vec<u8> {
        let (target, service) = match self {
            Self::Native => ("/v1/serve", "\"service\":\"generation\","),
            Self::ChatCompletions => ("/v1/chat/completions", ""),
        };
        let body = format!("{{{service}\"model\":\"{model}\",\"messages\":{messages}{extra}}}");
        format!(
            "POST {target} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {secret}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }
}

const ONE_TURN: &str = r#"[{"role":"user","content":"Witaj"}]"#;
const A_CHAT: &str = r#"[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"What is the capital of France?"},{"role":"assistant","content":"Paris."},{"role":"user","content":"And of Poland?"}]"#;

fn limits() -> GatherLimits {
    let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("a bound listener");
    GatherLimits::of(&server, Duration::from_secs(5))
}

/// What a gatherer reads off `bytes` with `makers`: the request, or the refusal the loop writes.
fn gathered(bytes: &[u8], makers: &PromptMakers) -> ServingResult<ServingRequest> {
    gathered_under(bytes, makers, &limits())
}

fn gathered_under(
    bytes: &[u8],
    makers: &PromptMakers,
    limits: &GatherLimits,
) -> ServingResult<ServingRequest> {
    gathered_within(
        bytes,
        makers,
        limits,
        &GatheredBytes::new(MAX_GATHERED_BYTES),
    )
}

/// [`gathered_under`], a made prompt's tokens charged to `budget`.
fn gathered_within(
    bytes: &[u8],
    makers: &PromptMakers,
    limits: &GatherLimits,
    budget: &GatheredBytes,
) -> ServingResult<ServingRequest> {
    let carried = crate::server::read_carried(bytes, limits, makers, budget)
        .expect("the whole request is carried");
    carried.into_request()
}

/// What the entry's preparation made of a prompt: its tokens, its stable prefix and whether it left reasoning open.
#[derive(Debug, PartialEq, Eq)]
struct Prepared {
    tokens: Vec<u32>,
    stable_prefix: Option<usize>,
    reasoning_open: bool,
}

/// The entry's preparation of `request` over `ports`, as a seating loop asks it (the stable prefix read).
fn prepared(world: &mut World, ports: &Ports, request: &ServingRequest) -> ServingResult<Prepared> {
    prepared_over(world, &ports.installed(), request)
}

/// [`prepared`] over any template and encoder (`ports`), the world's verifier and catalogue beside them.
fn prepared_over(
    world: &mut World,
    ports: &InstalledPorts<'_>,
    request: &ServingRequest,
) -> ServingResult<Prepared> {
    prepared_reading(world, ports, request, true)
}

/// [`prepared_over`], the stable prefix read only where `reads`.
fn prepared_reading(
    world: &mut World,
    ports: &InstalledPorts<'_>,
    request: &ServingRequest,
    reads: bool,
) -> ServingResult<Prepared> {
    let installed = InstalledPorts {
        verifier: Some(&world.verifier),
        catalog: Some(&world.catalog),
        template: ports.template,
        encoder: ports.encoder,
    };
    let clock = clock();
    let prepared = world.entry.prepare(
        request,
        &installed,
        &clock,
        &mut world.audit,
        &mut ServingTrace::new(),
        &|_| reads,
    )?;
    Ok(Prepared {
        tokens: prepared.tokens().to_vec(),
        stable_prefix: prepared.stable_prefix_tokens(),
        reasoning_open: prepared.reasoning_opened(),
    })
}

/// The entry's whole serving of `request` over `ports`.
fn served(
    world: &mut World,
    ports: &Ports,
    request: &ServingRequest,
) -> ServingResult<ServingOutcome> {
    let installed = InstalledPorts {
        verifier: Some(&world.verifier),
        catalog: Some(&world.catalog),
        ..ports.installed()
    };
    let clock = clock();
    let mut transport = CollectingTransport::new();
    world.entry.serve(
        request,
        &installed,
        &mut world.runtime,
        &mut world.encoder,
        &mut world.results,
        None,
        &clock,
        &mut world.audit,
        &mut transport,
    )
}

fn bundle() -> ContentHash {
    ContentHash::new(
        tenta_core_types::SchemaId::new("test-bundle", 1).expect("schema"),
        [7; 32],
    )
}

/// The templates the comparison runs over: the fixture's shapes, and three model files' declared templates.
/// A composition built afresh for each row.
type MakePorts = Box<dyn Fn() -> Ports>;

fn templates() -> Vec<(&'static str, MakePorts)> {
    let declared = |source: &'static str, bos: &'static str, eos: &'static str| {
        move || {
            Ports::of(
                ModelDeclaredTemplate::from_source(source, bos, eos, bundle())
                    .expect("the declared template renders"),
                251,
            )
        }
    };
    vec![
        (
            "fixture",
            Box::new(|| Ports::of(FixtureTemplate::new(), 11)),
        ),
        (
            "fixture opening",
            Box::new(|| Ports::of(FixtureTemplate::opening("assistant:"), 13)),
        ),
        (
            "fixture opening, marking",
            Box::new(|| {
                Ports::of(
                    FixtureTemplate::opening("assistant:").marking_turns_after_the_last_query(),
                    17,
                )
            }),
        ),
        (
            "fixture refusing the plain rendering",
            Box::new(|| {
                Ports::of(
                    FixtureTemplate::opening("assistant:").refusing_the_plain_rendering(),
                    19,
                )
            }),
        ),
        (
            "olmoe",
            Box::new(declared(
                include_str!("../testdata/olmoe-1b-7b-0924-instruct.chat_template.jinja"),
                "<|endoftext|>",
                "<|endoftext|>",
            )),
        ),
        (
            "qwen3.5-0.8b",
            Box::new(declared(
                include_str!("../testdata/qwen3.5-0.8b.chat_template.jinja"),
                "",
                "<|im_end|>",
            )),
        ),
        (
            "bielik-7b",
            Box::new(declared(
                include_str!("../testdata/bielik-7b.chat_template.jinja"),
                "<s>",
                "<|im_end|>",
            )),
        ),
        (
            "qwen3.8-27b",
            Box::new(declared(
                include_str!("../testdata/qwen3.8-27b.chat_template.jinja"),
                "",
                "<|im_end|>",
            )),
        ),
    ]
}

/// **A prompt its gatherer made is the prompt the loop makes**, token for token, with the same stable prefix and
/// the same open reasoning span, on both JSON roads, for every template the suite carries; and the loop encodes
/// nothing for it.
///
/// **Mutation.** Make the gatherer's prompt with any other function than the loop's (`entry::make_prompt`), take
/// it under another reasoning span, or drop its stable prefix: a row here fails.
#[test]
fn a_prompt_gathered_off_the_loop_is_the_one_the_loop_makes() {
    for (name, ports) in templates() {
        for reasoning in [
            ReasoningSpan::none(),
            ReasoningSpan::declared("<think>", "</think>").expect("a span"),
        ] {
            for road in Road::BOTH {
                for messages in [ONE_TURN, A_CHAT] {
                    let ports = ports();
                    let makers =
                        PromptMakers::of(vec![(MODEL.to_owned(), ports.maker(reasoning.clone()))]);
                    let bytes = road.bytes(SECRET, MODEL, messages, "");
                    let ahead = std::thread::scope(|scope| {
                        scope
                            .spawn(|| gathered(&bytes, &makers))
                            .join()
                            .expect("the gatherer")
                    })
                    .expect("the request is read");
                    let row = format!("{name} {reasoning:?} {road:?} {messages}");
                    assert!(
                        ahead.gathered_tokens(&ports.installed()).is_some(),
                        "{row}: no prompt was made ahead"
                    );
                    let loop_read = gathered(&bytes, &PromptMakers::none()).expect("read");
                    let mut world = World::new().declaring_reasoning(reasoning.clone());
                    let loop_thread = std::thread::current().id();
                    let made_off = prepared(&mut world, &ports, &ahead).expect("prepared");
                    assert_eq!(
                        ports.encoder.encodes_on(loop_thread),
                        0,
                        "{row}: the loop encoded a gathered prompt"
                    );
                    let made_on = prepared(&mut world, &ports, &loop_read).expect("prepared");
                    assert!(ports.encoder.encodes_on(loop_thread) > 0, "{row}");
                    assert_eq!(made_off, made_on, "{row}");
                }
            }
        }
    }
}

/// **A prompt is taken only from the ports that made it**: another composition's ports, the same types with the
/// same versions, make their own, on the loop, as before; a request put back keeps what it was given.
///
/// **Mutation.** Compare the ports by version alone, or by type: the second ports take the first's prompt and
/// the loop encodes nothing, which this refuses.
#[test]
fn a_prompt_made_by_other_ports_is_made_again_on_the_loop() {
    let first = Ports::of(FixtureTemplate::opening("assistant:"), 11);
    let second = Ports::of(FixtureTemplate::opening("assistant:"), 11);
    let makers = PromptMakers::of(vec![(MODEL.to_owned(), first.maker(ReasoningSpan::none()))]);
    let request = gathered(
        &Road::ChatCompletions.bytes(SECRET, MODEL, A_CHAT, ""),
        &makers,
    )
    .expect("read");
    let made_ahead = first.encoder.encodes();
    assert!(made_ahead > 0);
    let mut world = World::new();
    assert!(request.gathered_tokens(&second.installed()).is_none());
    let by_second = prepared(&mut world, &second, &request).expect("prepared");
    assert!(
        second.encoder.encodes() > 0,
        "the second ports took the first's prompt"
    );
    assert_eq!(first.encoder.encodes(), made_ahead);
    // the first ports, once the second kept their own: what the second made is theirs alone
    let second_encodes = second.encoder.encodes();
    let by_first = prepared(&mut World::new(), &first, &request).expect("prepared");
    assert_eq!(by_first, by_second);
    assert_eq!(first.encoder.encodes(), made_ahead);
    assert_eq!(second.encoder.encodes(), second_encodes);
    // a second preparation over the second ports takes the prompt they kept
    let _again = prepared(&mut world, &second, &request).expect("prepared");
    assert_eq!(second.encoder.encodes(), second_encodes);
}

/// **Every refusal stands where the loop gave it**: a malformed body, a refused credential before a template that
/// refuses, an unknown model, a template's refusal and a tokenizer's are answered over a gathered request as over
/// one the loop read, and a well-formed request is answered with the same text.
///
/// **Mutation.** Attach a refusal met while making the prompt to the request, or let the gatherer's prompt skip
/// the credential: the refused credential's rows answer the template's refusal and fail here.
#[test]
fn refusals_come_in_the_loops_order() {
    // the second composition's tokenizer refuses the long chat and takes the short turn
    let compositions = [
        Ports::of(
            FixtureTemplate::opening("assistant:").refusing_a_user_turn_after_a_result(),
            11,
        ),
        Ports::refusing_past(
            FixtureTemplate::opening("assistant:").refusing_a_user_turn_after_a_result(),
            11,
            64,
        ),
    ];
    let unknown_role = r#"[{"role":"narrator","content":"Once"}]"#;
    let after_a_result = r#"[{"role":"user","content":"a"},{"role":"tool","content":"b"},{"role":"user","content":"c"}]"#;
    for (composition, ports) in compositions.iter().enumerate() {
        let makers = PromptMakers::of(vec![(MODEL.to_owned(), ports.maker(ReasoningSpan::none()))]);
        for road in Road::BOTH {
            let cases: Vec<(&str, Vec<u8>)> = vec![
                ("served", road.bytes(SECRET, MODEL, ONE_TURN, "")),
                (
                    "served or refusing tokenizer",
                    road.bytes(SECRET, MODEL, A_CHAT, ""),
                ),
                ("malformed", {
                    let mut bytes = road.bytes("wrong", MODEL, A_CHAT, "");
                    let last = bytes.len() - 1;
                    bytes[last] = b',';
                    bytes
                }),
                (
                    "an unread field",
                    road.bytes("wrong", MODEL, A_CHAT, ",\"unknown_field\":1"),
                ),
                ("no messages", road.bytes(SECRET, MODEL, "[]", "")),
                (
                    "refused credential",
                    road.bytes("wrong", MODEL, ONE_TURN, ""),
                ),
                (
                    "refused credential, refusing tokenizer or served",
                    road.bytes("wrong", MODEL, A_CHAT, ""),
                ),
                (
                    "refused credential, refusing template",
                    road.bytes("wrong", MODEL, unknown_role, ""),
                ),
                (
                    "refused credential, unknown model",
                    road.bytes("wrong", "another-model", A_CHAT, ""),
                ),
                (
                    "unknown model",
                    road.bytes(SECRET, "another-model", A_CHAT, ""),
                ),
                (
                    "refusing template, role",
                    road.bytes(SECRET, MODEL, unknown_role, ""),
                ),
                (
                    "refusing template, turn",
                    road.bytes(SECRET, MODEL, after_a_result, ""),
                ),
            ];
            for (case, bytes) in cases {
                let row = format!("composition {composition} {road:?} {case}");
                let answer = |makers: &PromptMakers| -> String {
                    match gathered(&bytes, makers) {
                        Err(refusal) => format!("read: {refusal:?}"),
                        Ok(request) => match served(&mut World::new(), ports, &request) {
                            Ok(outcome) => format!("served: {:?}", outcome.text()),
                            Err(refusal) => format!("refused: {refusal:?}"),
                        },
                    }
                };
                let without = answer(&PromptMakers::none());
                let with = answer(&makers);
                assert_eq!(with, without, "{row}");
                let expected = match (case, composition) {
                    ("served", _) | ("served or refusing tokenizer", 0) => "served",
                    ("served or refusing tokenizer", _) => "refused: Tokenizer(LimitExceeded",
                    ("malformed" | "an unread field" | "no messages", _) => "read",
                    ("unknown model", _) => "refused: RequestFieldUnknownVariant",
                    ("refusing template, role", _) => "refused: RequestFieldUnknownVariant",
                    ("refusing template, turn", _) => "refused: ChatTemplateLacks",
                    _ => "refused: CredentialRefused",
                };
                assert!(with.starts_with(expected), "{row}: {with}");
            }
        }
    }
}

/// **Two models, each request made with its own model's template and tokenizer**, chosen by the `model` field; a
/// replica of a name takes the prompt its maker made; a name no maker serves is made by nobody.
///
/// **Mutation.** Choose the maker by anything but the request's model, or take the first maker always: the second
/// model's request carries the first's tokens and fails here.
#[test]
fn two_models_make_their_own_prompts() {
    const SECOND: &str = "second-model";
    let first = Ports::of(FixtureTemplate::new(), 11);
    let replica = Ports::of(FixtureTemplate::new(), 11);
    let second = Ports::of(FixtureTemplate::opening("model:"), 7);
    let mut first_maker = first.maker(ReasoningSpan::none());
    first_maker.serving_also(
        Arc::clone(&replica.template),
        replica.shared_encoder(),
        false,
    );
    let makers = PromptMakers::of(vec![
        (MODEL.to_owned(), first_maker),
        (SECOND.to_owned(), second.maker(ReasoningSpan::none())),
    ]);
    let direct = |ports: &Ports| {
        let turns = [
            PromptTurn::of("system", "You are a helpful assistant."),
            PromptTurn::of("user", "What is the capital of France?"),
            PromptTurn::of("assistant", "Paris."),
            PromptTurn::of("user", "And of Poland?"),
        ];
        let rendered = ports.template.render(&turns).expect("rendered");
        ports.encoder.inner.encode(&rendered).expect("encoded")
    };
    for road in Road::BOTH {
        let to_first = gathered(&road.bytes(SECRET, MODEL, A_CHAT, ""), &makers).expect("read");
        let to_second = gathered(&road.bytes(SECRET, SECOND, A_CHAT, ""), &makers).expect("read");
        let to_none =
            gathered(&road.bytes(SECRET, "third-model", A_CHAT, ""), &makers).expect("read");
        assert_eq!(
            to_first.gathered_tokens(&first.installed()),
            Some(direct(&first).as_slice())
        );
        assert_eq!(
            to_first.gathered_tokens(&replica.installed()),
            Some(direct(&replica).as_slice())
        );
        assert_eq!(to_first.gathered_tokens(&second.installed()), None);
        assert_eq!(
            to_second.gathered_tokens(&second.installed()),
            Some(direct(&second).as_slice())
        );
        assert_ne!(direct(&first), direct(&second));
        assert_eq!(to_second.gathered_tokens(&first.installed()), None);
        for ports in [&first, &replica, &second] {
            assert_eq!(to_none.gathered_tokens(&ports.installed()), None);
        }
    }
    assert_eq!(
        replica.encoder.encodes(),
        0,
        "a replica's encoder made a prompt"
    );
}

/// A doorway over a new listener whose gatherers make prompts with `ports`' maker, and the listener.
fn doorway_over(ports: &Ports) -> (HttpServer, Doorway) {
    let makers = PromptMakers::of(vec![(MODEL.to_owned(), ports.maker(ReasoningSpan::none()))]);
    let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("a bound listener");
    let doorway = Doorway::open(&server, KeepAliveLimits::production(), makers).expect("a doorway");
    (server, doorway)
}

/// `bytes` sent on a new connection and taken through `doorway` as the loop takes them: the request read and the
/// client's connection, kept open until the answer is compared.
fn through_the_doorway(
    server: &HttpServer,
    doorway: &Doorway,
    bytes: &[u8],
) -> (ServingRequest, TcpStream) {
    let mut client =
        TcpStream::connect(server.address().expect("the listener's address")).expect("a client");
    client.write_all(bytes).expect("the request is written");
    let arrival = doorway
        .next_within(Duration::from_secs(10))
        .expect("an arrival");
    let Ok(Arrived::Request(accepted)) = server.read_arrival(arrival, &clock()) else {
        panic!("a text request");
    };
    (accepted.request, client)
}

/// **Through the doorway, as a server runs it: a prompt is made off the loop only while the loop holds a request**.
/// With the loop holding none, the gatherer hands the request on unread and the loop reads and makes it, as before
/// prompts were made off the loop; once the loop holds one, the gatherer makes the next request's prompt and
/// the loop serves it encoding nothing. Both are answered as a request the loop read itself.
///
/// **Mutations.** Make a prompt whatever the loop holds: the idle loop's request arrives made and the first
/// assertion fails. Leave the doorway's makers unused (`read_ahead` not called), or read the arrival from the socket
/// again: the busy loop's request is encoded on the loop and this fails.
#[test]
fn the_doorway_makes_a_prompt_only_while_the_loop_holds_a_request() {
    let ports = Ports::of(FixtureTemplate::opening("assistant:"), 11);
    let (server, doorway) = doorway_over(&ports);
    let bytes = Road::ChatCompletions.bytes(SECRET, MODEL, A_CHAT, "");
    let loop_thread = std::thread::current().id();
    let alike = served(
        &mut World::new(),
        &ports,
        &gathered(&bytes, &PromptMakers::none()).expect("read"),
    )
    .expect("served");
    let on_the_loop = ports.encoder.encodes();

    let (idle, _client) = through_the_doorway(&server, &doorway, &bytes);
    assert_eq!(
        ports.encoder.encodes(),
        on_the_loop,
        "a prompt was made for an idle loop"
    );
    assert!(idle.gathered_tokens(&ports.installed()).is_none());
    let outcome = served(&mut World::new(), &ports, &idle).expect("served");
    assert!(ports.encoder.encodes_on(loop_thread) > on_the_loop);
    assert_eq!(outcome.text(), alike.text());
    assert_eq!(outcome.request(), alike.request());

    let _held = doorway.hold();
    let (busy, _client) = through_the_doorway(&server, &doorway, &bytes);
    let on_the_loop = ports.encoder.encodes_on(loop_thread);
    assert!(
        ports.encoder.encodes() > on_the_loop,
        "the gatherer made no prompt for a busy loop"
    );
    let outcome = served(&mut World::new(), &ports, &busy).expect("served");
    assert_eq!(
        ports.encoder.encodes_on(loop_thread),
        on_the_loop,
        "the loop encoded a gathered prompt"
    );
    assert_eq!(outcome.text(), alike.text());
    assert_eq!(outcome.request(), alike.request());
}

/// **A loop that takes up or lets go of a request between a gatherer's choice and its own take answers alike**: a request made ahead
/// for a loop that held a request and taken by the loop once idle is served from its made prompt; a request handed
/// on unread to an idle loop and taken once the loop holds a request is made on the loop; both answer, text and
/// request, as a request the loop read itself, on both JSON roads.
///
/// **Mutation.** Let the entry take a gathered prompt only while the loop holds a request, or drop an unread
/// request whose loop became busy: the first case encodes on the loop, the second is never answered.
#[test]
fn a_request_made_or_not_across_the_loops_turn_is_answered_alike() {
    let ports = Ports::of(FixtureTemplate::opening("assistant:"), 11);
    let (server, doorway) = doorway_over(&ports);
    let loop_thread = std::thread::current().id();
    for road in Road::BOTH {
        let bytes = road.bytes(SECRET, MODEL, A_CHAT, "");
        let alike = served(
            &mut World::new(),
            &ports,
            &gathered(&bytes, &PromptMakers::none()).expect("read"),
        )
        .expect("served");

        let held = doorway.hold();
        let (made, _client) = through_the_doorway(&server, &doorway, &bytes);
        drop(held);
        assert!(
            made.gathered_tokens(&ports.installed()).is_some(),
            "{road:?}"
        );
        let on_the_loop = ports.encoder.encodes_on(loop_thread);
        let outcome = served(&mut World::new(), &ports, &made).expect("served");
        assert_eq!(
            ports.encoder.encodes_on(loop_thread),
            on_the_loop,
            "{road:?}"
        );
        assert_eq!(outcome.text(), alike.text(), "{road:?}");
        assert_eq!(outcome.request(), alike.request(), "{road:?}");

        let (unmade, _client) = through_the_doorway(&server, &doorway, &bytes);
        let held = doorway.hold();
        assert!(
            unmade.gathered_tokens(&ports.installed()).is_none(),
            "{road:?}"
        );
        let outcome = served(&mut World::new(), &ports, &unmade).expect("served");
        assert!(
            ports.encoder.encodes_on(loop_thread) > on_the_loop,
            "{road:?}"
        );
        assert_eq!(outcome.text(), alike.text(), "{road:?}");
        assert_eq!(outcome.request(), alike.request(), "{road:?}");
        drop(held);
    }
}

/// **A gatherer's stack holds a request at every depth bound**: a body nested to the JSON reader's bound and one
/// past it, and a prompt made by a template nested to the template engine's block, expression and macro-call
/// bounds, each read and made on a thread of the gatherers' stack ([`crate::keepalive::READER_STACK`]). A bound
/// raised past what the stack holds aborts the process here, not on a server.
#[test]
fn a_gatherers_stack_holds_a_prompt_at_every_depth_bound() {
    let blocks = usize::try_from(tenta_templates::MAX_NESTING_DEPTH).expect("small");
    let expression = usize::try_from(tenta_templates::MAX_EXPRESSION_DEPTH).expect("small");
    let calls = tenta_templates::MAX_CALL_DEPTH;
    // the `for` is one block and the `if`s inside it the rest; the expression's root and its subscript are two levels
    // of it, the parentheses the rest; the macro is entered once and calls itself to the bound
    let source = |blocks: usize, expression: usize, calls: u32| {
        format!(
            "{{%- macro deep(n) -%}}{{%- if n > 0 -%}}{{{{ deep(n - 1) }}}}{{%- endif -%}}{{%- endmacro -%}}\
             {{%- for message in messages -%}}{opens}{{{{ {left}message['content']{right} }}}}{closes}{{%- endfor -%}}\
             {{{{ deep({depth}) }}}}",
            opens = "{% if true %}".repeat(blocks - 1),
            closes = "{% endif %}".repeat(blocks - 1),
            left = "(".repeat(expression - 2),
            right = ")".repeat(expression - 2),
            depth = calls - 1,
        )
    };
    let at = |blocks, expression, calls| {
        ModelDeclaredTemplate::from_source(&source(blocks, expression, calls), "", "", bundle())
    };
    // each bound is where it is measured: one past any of them is refused
    for past in [
        at(blocks + 1, expression, calls),
        at(blocks, expression + 1, calls),
        at(blocks, expression, calls + 1),
    ] {
        assert!(past.is_err(), "a template past a bound rendered");
    }
    let template = at(blocks, expression, calls).expect("a template at the bounds renders");
    let ports = Ports::of(template, 251);
    let makers = PromptMakers::of(vec![(MODEL.to_owned(), ports.maker(ReasoningSpan::none()))]);
    let limits = limits();
    let bound = usize::try_from(
        limits
            .body_limits
            .allowance(tenta_structured_output::limits::LimitKind::NestingDepth),
    )
    .expect("small");
    // the body's object is one level, the field's arrays the rest
    let nested = |depth: usize| {
        Road::Native.bytes(
            SECRET,
            MODEL,
            ONE_TURN,
            &format!(
                ",\"nested\":{}1{}",
                "[".repeat(depth - 1),
                "]".repeat(depth - 1)
            ),
        )
    };
    let rows = [
        nested(bound),
        nested(bound + 1),
        Road::Native.bytes(SECRET, MODEL, ONE_TURN, ""),
    ];
    let made = std::thread::Builder::new()
        .stack_size(crate::keepalive::READER_STACK)
        .spawn(move || {
            rows.iter()
                .map(|bytes| {
                    gathered_under(bytes, &makers, &limits).map(|request| {
                        request
                            .gathered_tokens(&ports.installed())
                            .map(<[u32]>::len)
                    })
                })
                .collect::<Vec<_>>()
        })
        .expect("a thread")
        .join()
        .expect("the gatherer's stack held");
    // past the reader's nesting the body is refused for its depth; at it, for the field it names
    assert!(
        matches!(
            &made[0],
            Err(ServingRefusal::RequestFieldNotImplemented { .. })
        ),
        "{:?}",
        made[0]
    );
    assert!(made[1].is_err(), "{:?}", made[1]);
    assert_ne!(
        format!("{:?}", made[0]),
        format!("{:?}", made[1]),
        "the nesting bound is not where it was measured"
    );
    assert!(
        matches!(made[2], Ok(Some(tokens)) if tokens > 0),
        "{:?}",
        made[2]
    );
}

/// **A model file's own template and tokenizer make the same ids on a gatherer as on the loop**: the prompt a
/// gatherer made with the file's declared template and the shared handle on its tokenizer
/// ([`crate::model::AdmittedPromptEncoder`], as `tenta serve` installs it) is the one the loop's encode of the same
/// rendering answers, and the one the entry's preparation answers over the same ports, on both JSON roads. Every
/// file of the list present under the test models directory is checked; an absent one is skipped and named.
#[test]
#[ignore = "reads model files from <test models>"]
fn a_models_own_tokenizer_makes_the_same_ids_off_the_loop() {
    use crate::model::{AdmittedModel, AdmittedPromptEncoder, ModelAdmissionBody, PromptFraming};
    let mut checked = 0;
    for file in [
        "bench/bielik-7b-Q4_K_M.gguf",
        "bench/Qwen3.5-0.8B-Q4_K_M.gguf",
        "bench/gemma-4-E2B_q4_0-it.gguf",
        "olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
        "bench/qwen38-27b-Q4_K_M.gguf",
    ] {
        let path = std::path::Path::new(tenta_test_models::path(file));
        if !path.exists() {
            eprintln!("skipped: {file} is absent");
            continue;
        }
        let mut body = ModelAdmissionBody::prepare();
        assert!(
            AdmittedModel::admit(&mut body, path),
            "{file} admitted: {:?}",
            body.refusal().map(|cause| cause.to_string())
        );
        let model = body.model().expect("the admitted model");
        let template: SharedTemplate =
            Arc::new(ModelDeclaredTemplate::of(model).expect("the declared template"));
        let framing = PromptFraming::NoneAdded;
        let encoder: SharedEncoder = Arc::new(AdmittedPromptEncoder::over(model, framing));
        let makers = PromptMakers::of(vec![(
            MODEL.to_owned(),
            PromptMaker::new(
                Arc::clone(&template),
                Arc::clone(&encoder),
                Arc::new(FixtureVerifier::new()),
                ReasoningSpan::none(),
                true,
            ),
        )]);
        let ports = InstalledPorts {
            verifier: None,
            template: Some(template.as_ref()),
            encoder: Some(encoder.as_ref()),
            catalog: None,
        };
        for road in Road::BOTH {
            for messages in [ONE_TURN, A_CHAT] {
                let row = format!("{file} {road:?} {messages}");
                let bytes = road.bytes(SECRET, MODEL, messages, "");
                let ahead = std::thread::scope(|scope| {
                    scope
                        .spawn(|| gathered(&bytes, &makers))
                        .join()
                        .expect("the gatherer")
                })
                .expect("the request is read");
                let made = ahead
                    .gathered_tokens(&ports)
                    .expect("a prompt was made ahead")
                    .to_vec();
                // the loop's own road before the gatherers: the declared rendering, the model's encoder
                let rendered = template
                    .render_with(ahead.turns(), &ahead.render_context())
                    .expect("rendered");
                let on_the_loop = model
                    .encoder_with(framing)
                    .expect("the model's encoder")
                    .encode(&rendered)
                    .expect("encoded");
                assert_eq!(made, on_the_loop, "{row}");
                let loop_read = gathered(&bytes, &PromptMakers::none()).expect("read");
                let off = prepared_over(&mut World::new(), &ports, &ahead).expect("prepared");
                let on = prepared_over(&mut World::new(), &ports, &loop_read).expect("prepared");
                assert_eq!(off, on, "{row}");
                assert_eq!(off.tokens, made, "{row}");
            }
        }
        checked += 1;
    }
    assert!(checked > 0, "no model file of the list is present");
}

/// **A request presenting another credential buys no prompt**: the maker's verifier refuses its bearer, so the
/// gatherer parses its JSON and stops; the loop refuses the credential as it always did.
///
/// **Mutation.** Drop the verifier's check from `make_ahead`: the stranger's prompt is encoded and this fails.
#[test]
fn a_stranger_buys_no_prompt() {
    let ports = Ports::of(FixtureTemplate::opening("assistant:"), 11);
    let makers = PromptMakers::of(vec![(MODEL.to_owned(), ports.maker(ReasoningSpan::none()))]);
    for road in Road::BOTH {
        let request = gathered(&road.bytes("wrong", MODEL, A_CHAT, ""), &makers).expect("read");
        assert!(request.gathered_tokens(&ports.installed()).is_none());
        assert_eq!(ports.encoder.encodes(), 0, "{road:?}");
        assert!(matches!(
            served(&mut World::new(), &ports, &request),
            Err(ServingRefusal::CredentialRefused)
        ));
        assert_eq!(ports.encoder.encodes(), 0, "{road:?}");
    }
}

/// **A made prompt's tokens are charged to the gathered-bytes budget until the loop takes the request**: a budget
/// that cannot hold them leaves the request unmade (the loop makes it), and the hold goes when the carried read does.
///
/// **Mutation.** Keep a prompt the budget refused, or never give the hold back: a row here fails.
#[test]
fn a_made_prompt_is_held_by_the_gathered_bytes_budget() {
    let ports = Ports::of(FixtureTemplate::opening("assistant:"), 11);
    let makers = PromptMakers::of(vec![(MODEL.to_owned(), ports.maker(ReasoningSpan::none()))]);
    let bytes = Road::ChatCompletions.bytes(SECRET, MODEL, A_CHAT, "");
    let limits = limits();
    let small = GatheredBytes::new(64);
    let unmade = gathered_within(&bytes, &makers, &limits, &small).expect("read");
    assert!(unmade.gathered_tokens(&ports.installed()).is_none());
    assert_eq!(small.held(), 0);
    let budget = GatheredBytes::new(MAX_GATHERED_BYTES);
    let carried = crate::server::read_carried(&bytes, &limits, &makers, &budget).expect("carried");
    let held = budget.held();
    assert!(held > 4 * 100, "a made prompt holds {held} B");
    let request = carried.into_request().expect("read");
    assert_eq!(budget.held(), 0, "the hold outlived the carried read");
    assert!(request.gathered_tokens(&ports.installed()).is_some());
}

/// **A composition that can never read a stable prefix has none measured ahead**: its maker renders and encodes the
/// prompt once; a preparation that does not read the figure takes the prompt, and one that reads it (the runtime
/// answered otherwise at the preparation) makes it itself, with the figure the loop always measured.
///
/// **Mutation.** Measure whatever the maker says, or take an unmeasured prompt where the figure is read: a count or the
/// figure here fails.
#[test]
fn a_maker_that_reads_no_stable_prefix_measures_none() {
    let ports = Ports::of(FixtureTemplate::opening("assistant:"), 11);
    let makers = PromptMakers::of(vec![(
        MODEL.to_owned(),
        ports.maker_measuring(ReasoningSpan::none(), false),
    )]);
    let bytes = Road::Native.bytes(SECRET, MODEL, A_CHAT, "");
    let ahead = gathered(&bytes, &makers).expect("read");
    assert_eq!(
        ports.encoder.encodes(),
        1,
        "the maker measured a stable prefix"
    );
    let unread =
        prepared_reading(&mut World::new(), &ports.installed(), &ahead, false).expect("prepared");
    assert_eq!(
        ports.encoder.encodes(),
        1,
        "the loop encoded a prompt it could take"
    );
    assert_eq!(unread.stable_prefix, None);
    // another request: a preparation keeps the prompt it took on its request, as one put back to its queue
    let ahead = gathered(&bytes, &makers).expect("read");
    let made_ahead = ports.encoder.encodes();
    let read =
        prepared_reading(&mut World::new(), &ports.installed(), &ahead, true).expect("prepared");
    assert!(
        ports.encoder.encodes() > made_ahead,
        "the loop took an unmeasured prompt"
    );
    let loop_read = gathered(&bytes, &PromptMakers::none()).expect("read");
    let on_the_loop = prepared_reading(&mut World::new(), &ports.installed(), &loop_read, true)
        .expect("prepared");
    assert_eq!(read, on_the_loop);
    assert!(read.stable_prefix.is_some());
}

/// The fixture's template, whose rendering without the generation prompt is cut by the sandbox's wall clock: what a
/// loaded gatherer's measurement meets.
struct ClockCut(FixtureTemplate);

impl ChatTemplateRenderer for ClockCut {
    fn render(&self, turns: &[PromptTurn]) -> ServingResult<PromptText> {
        self.0.render(turns)
    }

    fn render_without_generation_prompt(
        &self,
        _turns: &[PromptTurn],
        _context: &crate::ports::RenderContext<'_>,
    ) -> ServingResult<Option<PromptText>> {
        Err(ServingRefusal::ChatTemplateRefusedTheConversation(
            Box::new(tenta_templates::TemplateRefusal::Processor(Box::new(
                tenta_processors::ProcessorRefusal::SandboxDeadlineExceeded {
                    elapsed_micros: 250_001,
                    budget_micros: 250_000,
                },
            ))),
        ))
    }

    fn template_version(&self) -> ContentHash {
        self.0.template_version()
    }
}

/// **A measurement the template's wall clock cut is no figure the loop takes**: the gatherer's prompt carries no
/// figure and no note, a preparation that reads the figure makes the prompt itself (so the figure never depends on
/// the gatherers' load), and one that does not read it takes the gathered prompt.
///
/// **Mutation.** Carry the clock's refusal as a `NotMeasured` note and take the prompt: the loop encodes nothing where
/// it reads the figure and this fails.
#[test]
fn a_measurement_the_clock_cut_is_made_again_on_the_loop() {
    let ports = Ports::of(ClockCut(FixtureTemplate::opening("assistant:")), 11);
    let makers = PromptMakers::of(vec![(MODEL.to_owned(), ports.maker(ReasoningSpan::none()))]);
    let bytes = Road::ChatCompletions.bytes(SECRET, MODEL, A_CHAT, "");
    let ahead = gathered(&bytes, &makers).expect("read");
    assert!(ahead.gathered_tokens(&ports.installed()).is_some());
    let made_ahead = ports.encoder.encodes();
    let _unread =
        prepared_reading(&mut World::new(), &ports.installed(), &ahead, false).expect("prepared");
    assert_eq!(
        ports.encoder.encodes(),
        made_ahead,
        "the loop encoded a prompt it could take"
    );
    // another request: a preparation keeps the prompt it took on its request, as one put back to its queue
    let ahead = gathered(&bytes, &makers).expect("read");
    let made_ahead = ports.encoder.encodes();
    let _read =
        prepared_reading(&mut World::new(), &ports.installed(), &ahead, true).expect("prepared");
    assert!(
        ports.encoder.encodes() > made_ahead,
        "the loop took a figure the clock cut"
    );
}
