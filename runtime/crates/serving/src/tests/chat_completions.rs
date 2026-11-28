// =============================================================================
// File: tests/chat_completions.rs
// Description: The chat-completions dialect over a real socket: the shape a stock client library
//              reads, the refusals it can act on, and the proof that both routes are one entry.
// Example: cargo test -p tenta-serving chat_completions
// =============================================================================

//! Every test here writes bytes to a `TcpListener` this crate bound and reads what came back,
//! because the claim of the round is about a *server* a client can talk to. A test that called
//! `read_chat_completions` and `write_chat_completion` in the same breath would prove the two
//! agree with each other and nothing about whether anything answers on the wire.
//!
//! The evidence for the same claim taken against a real client library and a real model on the
//! card is `evidence/TF-P02-024/a-client-can-call-it.md`; these are the parts of it that can be
//! held still.

use super::{World, http_body, json_u64};
use crate::fixture::{MODEL, SECRET, clock};
use crate::http::HttpLimits;
use crate::ports::InstalledPorts;
use crate::server::HttpServer;
use std::io::{Read, Write};
use std::net::TcpStream;
use tenta_structured_output::json::{JsonValue, parse_json};
use tenta_structured_output::limits::GrammarLimits;

/// One request, written to a real socket, and everything that came back.
///
/// The world is handed in rather than built here so a test can send **two** requests to one entry
/// and see that the second one knows about the first — which is how a composition is told from a
/// pair of them.
fn speak(world: &mut World, method_and_target: &str, headers: &str, body: &str) -> String {
    let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("a bound listener");
    let address = server.address().expect("the listener's address");
    let request = format!(
        "{method_and_target} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {SECRET}\r\n\
         Content-Type: application/json\r\n{headers}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let client = std::thread::spawn(move || {
        let mut stream = TcpStream::connect(address).expect("a connected client");
        stream
            .write_all(request.as_bytes())
            .expect("the request is written");
        let mut answer = Vec::new();
        stream.read_to_end(&mut answer).expect("the answer is read");
        String::from_utf8_lossy(&answer).into_owned()
    });
    let secure = clock();
    let ports = InstalledPorts {
        verifier: Some(&world.verifier),
        template: Some(&world.template),
        encoder: Some(&world.prompt_encoder),
        catalog: Some(&world.catalog),
    };
    // The outcome is deliberately dropped: what these tests read is what reached the socket. A
    // refusal is an `Err` here and is still an answer on the wire, which is the whole point.
    let _outcome = server.accept_one(
        &mut world.entry,
        &ports,
        &mut world.runtime,
        &mut world.encoder,
        &mut world.results,
        &mut crate::server::GraphRoutes::none(),
        &secure,
        &mut world.audit,
    );
    client.join().expect("the client thread")
}

/// The body a stock client library sends. Nothing in it is this server's.
fn standard_body(extra: &str) -> String {
    format!(
        "{{\"model\":\"{MODEL}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Witaj\"}}]{extra}}}"
    )
}

fn chat(world: &mut World, extra: &str) -> String {
    speak(
        world,
        "POST /v1/chat/completions",
        "",
        &standard_body(extra),
    )
}

/// Every `data:` payload of an event stream, in order, with the sentinel kept as it arrived.
fn data_frames(answer: &str) -> Vec<String> {
    answer
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(str::to_owned)
        .collect()
}

fn field<'body>(body: &'body JsonValue, path: &[&str]) -> Option<&'body JsonValue> {
    let mut at = body;
    for step in path {
        at = at.get(step)?;
    }
    Some(at)
}

fn text_at(body: &JsonValue, path: &[&str]) -> Option<String> {
    field(body, path)
        .and_then(JsonValue::as_str)
        .map(str::to_owned)
}

/// The first choice of an answer or a chunk.
fn choice(body: &JsonValue) -> &JsonValue {
    body.get("choices")
        .and_then(JsonValue::as_array)
        .and_then(<[JsonValue]>::first)
        .expect("an answer carries one choice")
}

// ---- the shape a client reads ----------------------------------------------------------------

/// A body no part of which this server designed is answered with an object no part of which this
/// server designed.
///
/// **Mutation caught:** any field of the shape dropped or renamed — `object`, `created`, the
/// `choices` array, `message.role`, `finish_reason`, or the whole `usage` object. A client library
/// deserialises this into a typed model, so a missing `object` or a `choices` that is not an array
/// is not a cosmetic difference: it is a client that raises instead of answering. Deleting any one
/// line of `write_chat_completion` fails an assertion here by name.
#[test]
fn a_standard_request_is_answered_in_the_standard_shape() {
    let mut world = World::new();
    let answer = chat(&mut world, ",\"max_tokens\":8");

    assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
    assert!(
        answer.contains("Content-Type: application/json"),
        "a non-streaming chat completion is one JSON object: {answer}"
    );
    let body = http_body(&answer);

    assert_eq!(
        text_at(&body, &["object"]).as_deref(),
        Some("chat.completion"),
        "{answer}"
    );
    assert_eq!(
        text_at(&body, &["model"]).as_deref(),
        Some(MODEL),
        "the answer names the model the request asked for: {answer}"
    );
    assert!(
        text_at(&body, &["id"]).is_some_and(|id| id.starts_with("chatcmpl-")),
        "{answer}"
    );
    assert!(
        json_u64(&body, "created").is_some(),
        "`created` is the second the answer was made, and a client shows it: {answer}"
    );
    let choice = choice(&body);
    assert_eq!(
        json_u64(choice, "index"),
        Some(0),
        "the one choice is index zero: {answer}"
    );
    assert_eq!(
        text_at(choice, &["message", "role"]).as_deref(),
        Some("assistant"),
        "{answer}"
    );
    assert!(
        text_at(choice, &["message", "content"]).is_some(),
        "the answer's text is in `message.content`: {answer}"
    );
    assert_eq!(
        text_at(choice, &["finish_reason"]).as_deref(),
        Some("stop"),
        "the default fixture run ends on the end-of-sequence token: {answer}"
    );

    let usage = body.get("usage").expect("an answer carries its usage");
    let prompt = json_u64(usage, "prompt_tokens").expect("a prompt token count");
    let completion = json_u64(usage, "completion_tokens").expect("a completion token count");
    assert_eq!(
        json_u64(usage, "total_tokens"),
        Some(prompt + completion),
        "the total is the two counts and is not a third number: {answer}"
    );
}

/// The answer's text and counts are the answer the entry produced, field by field.
///
/// **Mutation caught:** a writer that renders the *request's* model, a stale count, or an empty
/// content while still producing a well-formed object. The shape being right is not the claim; the
/// claim is that the shape carries this run.
#[test]
fn the_standard_shape_carries_this_run_and_not_a_well_formed_blank() {
    let mut world = World::new();
    let direct = world
        .serve(&super::generation())
        .expect("the direct request is served")
        .into_generated()
        .expect("a generation answer");

    let answer = chat(&mut world, "");
    let body = http_body(&answer);
    let choice = choice(&body);

    assert_eq!(
        text_at(choice, &["message", "content"]).as_deref(),
        Some(direct.text()),
        "{answer}"
    );
    let usage = body.get("usage").expect("a usage object");
    assert_eq!(
        json_u64(usage, "prompt_tokens"),
        u64::try_from(direct.prompt_tokens()).ok(),
        "{answer}"
    );
    assert_eq!(
        json_u64(usage, "completion_tokens"),
        u64::try_from(direct.generated_tokens()).ok(),
        "{answer}"
    );
}

/// The three things the standard shape has nowhere to put are in the answer, always, under a name
/// the shape does not use.
///
/// **Mutation caught:** rendering `tentaforge` only when it has something to say — the exact way a client finds out
/// a field exists by losing data. An ordinary answer carries a `trace` identical to the native body's, asserted on a
/// run with nothing unusual in it; the object carries no `unfinished_bytes` since the owner's decision of 2026-11-20
/// (such bytes are U+FFFD in the text).
#[test]
fn the_answer_carries_what_the_standard_shape_has_no_field_for() {
    let mut world = World::new();
    let direct = world
        .serve(&super::generation())
        .expect("the direct request is served")
        .into_generated()
        .expect("a generation answer");

    let answer = chat(&mut world, "");
    let body = http_body(&answer);
    let extension = body
        .get("tentaforge")
        .expect("the answer carries the fields the shape has no home for");

    assert!(
        extension.get("unfinished_bytes").is_none(),
        "the extension carries no unfinished bytes since they are U+FFFD in the text: {answer}"
    );
    assert_eq!(
        text_at(extension, &["trace"]).as_deref(),
        Some(direct.trace().render().as_str()),
        "the trace is the same trace the native body carries: {answer}"
    );
    assert_eq!(
        text_at(extension, &["measurement_point"]).as_deref(),
        Some(direct.measurement_point()),
        "{answer}"
    );
    assert_eq!(
        text_at(extension, &["stop_reason"]).as_deref(),
        Some("the end-of-sequence token"),
        "the exact reason survives the narrowing `finish_reason` performs: {answer}"
    );
    assert_eq!(
        json_u64(extension, "request"),
        Some(direct.request().get() + 1),
        "the extension carries this server's own request number, and it is the second request this \
         entry has answered: {answer}"
    );
}

/// Six stop conditions become two words, and the word is not always `stop`.
///
/// **Mutation caught:** a `finish_reason` written as the constant `"stop"`. That mutation passes
/// every other test in this file — the shape is right, the text is right, the counts are right —
/// and tells every client that an answer cut off by its token budget is a complete answer. It is
/// the single most consequential field of the shape and the easiest one to fake.
#[test]
fn a_truncated_answer_says_so_in_the_field_the_shape_has_for_it() {
    let mut ended = World::new();
    let natural = chat(&mut ended, "");
    assert_eq!(
        text_at(choice(&http_body(&natural)), &["finish_reason"]).as_deref(),
        Some("stop"),
        "the end-of-sequence token is the model saying it finished: {natural}"
    );

    let mut cut = World::new();
    let truncated = chat(&mut cut, ",\"max_tokens\":2");
    let body = http_body(&truncated);
    assert_eq!(
        text_at(choice(&body), &["finish_reason"]).as_deref(),
        Some("length"),
        "a run that spent its token budget is not a run that finished: {truncated}"
    );
    assert_eq!(
        text_at(
            body.get("tentaforge").expect("the extension"),
            &["stop_reason"]
        )
        .as_deref(),
        Some("the token budget"),
        "and the exact condition is still there: {truncated}"
    );
}

// ---- one composition -------------------------------------------------------------------------

/// The same conversation through both routes, against one entry, is one composition.
///
/// **Mutation caught:** a second `ServingEntry`, a second `assemble`, or a chat route that
/// short-circuits any step of `ARCH-REQUEST-FLOW`. Three things are compared and each one is
/// something two compositions could not do: the answers are the same text, the traces are the same
/// twenty-six-step sequence, and the request identifiers are **consecutive** — a second entry mints
/// from one and would answer `1` twice.
#[test]
fn the_two_dialects_are_one_composition() {
    let mut world = World::new();

    let native = speak(
        &mut world,
        "POST /v1/serve",
        "",
        &format!(
            "{{\"service\":\"generation\",\"model\":\"{MODEL}\",\
             \"messages\":[{{\"role\":\"user\",\"content\":\"Witaj\"}}]}}"
        ),
    );
    let standard = chat(&mut world, "");

    let native_body = http_body(&native);
    let standard_body = http_body(&standard);

    assert_eq!(
        text_at(&native_body, &["text"]),
        text_at(choice(&standard_body), &["message", "content"]),
        "two routes, one answer:\n{native}\n{standard}"
    );
    assert_eq!(
        text_at(&native_body, &["trace"]),
        text_at(
            standard_body.get("tentaforge").expect("the extension"),
            &["trace"]
        ),
        "two routes, one flow:\n{native}\n{standard}"
    );
    let first = json_u64(&native_body, "request").expect("a request number");
    let second = json_u64(
        standard_body.get("tentaforge").expect("the extension"),
        "request",
    )
    .expect("a request number");
    assert_eq!(
        second,
        first + 1,
        "one entry mints one sequence of request identifiers; two would both start at one:\n\
         {native}\n{standard}"
    );
    assert_eq!(
        json_u64(&native_body, "prompt_tokens"),
        json_u64(
            standard_body.get("usage").expect("a usage object"),
            "prompt_tokens"
        ),
        "two routes, one tokenizer:\n{native}\n{standard}"
    );
}

// ---- refusals a client can act on --------------------------------------------------------------

/// A field this build does not implement is refused, and the refusal names it.
///
/// **Mutation caught:** dropping the call to `refuse_fields_this_build_does_not_implement`, which
/// is the server as it stood this morning. `user` is the field chosen on purpose: it changes no
/// answer, so a lenient reader would wave it through, and it is an abuse-tracking label its sender
/// believes is being recorded. Nothing here records it, so `200` would be a promise this deployment
/// does not keep.
#[test]
fn a_field_this_build_does_not_implement_is_refused_by_name() {
    let mut world = World::new();
    let answer = chat(&mut world, ",\"user\":\"someone\"");

    assert!(answer.starts_with("HTTP/1.1 400"), "{answer}");
    let body = http_body(&answer);
    assert_eq!(
        text_at(&body, &["error", "param"]).as_deref(),
        Some("user"),
        "a client told `400` and not which field has to bisect its own body: {answer}"
    );
    assert_eq!(
        text_at(&body, &["error", "type"]).as_deref(),
        Some("invalid_request_error"),
        "{answer}"
    );
    assert_eq!(
        json_u64(body.get("error").expect("an error object"), "status"),
        Some(400),
        "{answer}"
    );
}

/// The relaxation is exactly one field, and it is accepted only at the value that asks for what
/// already happens.
///
/// **Mutation caught:** reading `n` and ignoring it, which answers one completion to a request that
/// asked for four and bills for one. `n: 1` is answered because it describes this server exactly;
/// `n: 2` is refused with the range it was compared against, which is `[1, 1]` and says so.
#[test]
fn only_the_value_that_asks_for_what_happens_is_accepted() {
    let mut one = World::new();
    let admitted = chat(&mut one, ",\"n\":1");
    assert!(admitted.starts_with("HTTP/1.1 200 OK"), "{admitted}");

    let mut four = World::new();
    let refused = chat(&mut four, ",\"n\":4");
    assert!(refused.starts_with("HTTP/1.1 400"), "{refused}");
    assert_eq!(
        text_at(&http_body(&refused), &["error", "param"]).as_deref(),
        Some("n"),
        "{refused}"
    );
}

/// The native route refuses a field it used to accept and ignore.
///
/// **Mutation caught:** the allowlist applied to the standard route and not to this one — two
/// encodings of one rule, which is how the two drift. The claim at the top of `wire.rs` was that
/// an unknown *variant* is a refusal; a whole unknown *field* was never looked at, on either route.
#[test]
fn the_native_route_refuses_a_field_it_used_to_ignore() {
    let mut world = World::new();
    let answer = speak(
        &mut world,
        "POST /v1/serve",
        "",
        &format!(
            "{{\"service\":\"generation\",\"model\":\"{MODEL}\",\
             \"messages\":[{{\"role\":\"user\",\"content\":\"Witaj\"}}],\"logprobs\":true}}"
        ),
    );
    assert!(
        answer.starts_with("HTTP/1.1 400"),
        "a field this build does not implement is a refusal on both routes: {answer}"
    );
    // The native route keeps the native refusal body: the field name is in the server's log and the
    // audit, and this shape has no place for it. That difference is the dialect, not a leak.
    let body = http_body(&answer);
    assert_eq!(
        text_at(&body, &["error"]).as_deref(),
        Some("bad request"),
        "{answer}"
    );
}

/// Two spellings of one budget, both read, and a body carrying both refused rather than resolved.
///
/// **Mutation caught:** a precedence — "`max_tokens` wins" — which answers a body whose author does
/// not know which of the two this server reads, with a budget they may not have meant, and says
/// nothing.
#[test]
fn both_spellings_of_the_token_budget_are_read_and_neither_wins_silently() {
    let mut newer = World::new();
    let admitted = chat(&mut newer, ",\"max_completion_tokens\":2");
    assert!(admitted.starts_with("HTTP/1.1 200 OK"), "{admitted}");
    assert_eq!(
        text_at(choice(&http_body(&admitted)), &["finish_reason"]).as_deref(),
        Some("length"),
        "the newer spelling reaches the budget and the budget stops the run: {admitted}"
    );

    let mut both = World::new();
    let refused = chat(&mut both, ",\"max_tokens\":8,\"max_completion_tokens\":2");
    assert!(refused.starts_with("HTTP/1.1 400"), "{refused}");
    assert_eq!(
        text_at(&http_body(&refused), &["error", "param"]).as_deref(),
        Some("max_tokens"),
        "{refused}"
    );
}

/// A turn's content arrives as a string or as typed text parts, and a part this build cannot read
/// is refused by its type.
///
/// **Mutation caught:** joining the text parts a build understands and skipping the rest — which
/// answers a request that carried a picture with an answer that never saw it, and gives the client
/// no way to tell.
#[test]
fn content_arrives_as_a_string_or_as_typed_parts() {
    let mut parts = World::new();
    let answer = speak(
        &mut parts,
        "POST /v1/chat/completions",
        "",
        &format!(
            "{{\"model\":\"{MODEL}\",\"messages\":[{{\"role\":\"user\",\
             \"content\":[{{\"type\":\"text\",\"text\":\"Witaj\"}}]}}]}}"
        ),
    );
    assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");

    let mut picture = World::new();
    let refused = speak(
        &mut picture,
        "POST /v1/chat/completions",
        "",
        &format!(
            "{{\"model\":\"{MODEL}\",\"messages\":[{{\"role\":\"user\",\
             \"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"http://x/y.png\"}}}}]}}]}}"
        ),
    );
    assert!(refused.starts_with("HTTP/1.1 400"), "{refused}");
    assert_eq!(
        text_at(&http_body(&refused), &["error", "param"]).as_deref(),
        Some("content[].image_url.url (a remote address is never fetched; send a data: URL)"),
        "a remote image address is refused by name: {refused}"
    );

    // A data: URL is read, and a template without image support refuses it by name.
    let mut inline = World::new();
    let refused = speak(
        &mut inline,
        "POST /v1/chat/completions",
        "",
        &format!(
            "{{\"model\":\"{MODEL}\",\"messages\":[{{\"role\":\"user\",\
             \"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/png;base64,Zm9v\"}}}}]}}]}}"
        ),
    );
    assert!(refused.starts_with("HTTP/1.1 400"), "{refused}");
    assert_eq!(
        text_at(&http_body(&refused), &["error", "param"]).as_deref(),
        Some("image_url"),
        "{refused}"
    );
}

/// A refusal on the standard route is an object a standard client can surface.
///
/// **Mutation caught:** writing the native `{"error":"…","status":n}` on this route. A client
/// library reads `error.message`; handed a string where it expects an object it either raises
/// something unrelated or shows nothing, and the operator's first sight of the real refusal is the
/// server's own log.
#[test]
fn a_refusal_on_the_standard_route_is_the_shape_a_client_can_read() {
    let mut world = World::new();
    let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict()).expect("a bound listener");
    let address = server.address().expect("the listener's address");
    let body = standard_body("");
    // No `Authorization` header at all: there is no anonymous path, and this is the refusal every
    // client meets first when it is pointed at the wrong deployment.
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let client = std::thread::spawn(move || {
        let mut stream = TcpStream::connect(address).expect("a connected client");
        stream
            .write_all(request.as_bytes())
            .expect("the request is written");
        let mut answer = String::new();
        stream
            .read_to_string(&mut answer)
            .expect("the answer is read");
        answer
    });
    let secure = clock();
    let ports = InstalledPorts {
        verifier: Some(&world.verifier),
        template: Some(&world.template),
        encoder: Some(&world.prompt_encoder),
        catalog: Some(&world.catalog),
    };
    let refused = server.accept_one(
        &mut world.entry,
        &ports,
        &mut world.runtime,
        &mut world.encoder,
        &mut world.results,
        &mut crate::server::GraphRoutes::none(),
        &secure,
        &mut world.audit,
    );
    assert!(refused.is_err(), "a request with no credential is refused");
    let answer = client.join().expect("the client thread");

    assert!(answer.starts_with("HTTP/1.1 401"), "{answer}");
    let body = http_body(&answer);
    assert_eq!(
        text_at(&body, &["error", "message"]).as_deref(),
        Some("unauthenticated"),
        "{answer}"
    );
    assert_eq!(
        text_at(&body, &["error", "type"]).as_deref(),
        Some("authentication_error"),
        "{answer}"
    );
    assert!(
        field(&body, &["error", "param"]).is_some_and(|param| *param == JsonValue::Null),
        "a refusal about no field of the body names no parameter, and says `null` rather than \
         leaving the key out: {answer}"
    );
    assert!(
        !answer.contains(SECRET),
        "no refusal carries credential material: {answer}"
    );
}

// ---- the answer as it is produced --------------------------------------------------------------

/// `stream: true` is answered with the standard framing: unnamed frames, a closing chunk and the
/// sentinel.
///
/// **Mutation caught:** reusing the native `event: fragment` / `event: answer` naming, or dropping
/// `data: [DONE]`. Both were measured against a stock client rather than assumed — see
/// `evidence/TF-P02-024/raw/sse-shape-probe-2026-08-26.txt`, where the named framing happens not to
/// break `openai-python 3.3.1`. It is refused anyway: the sentinel is what the wider ecosystem's
/// parsers key on, and this route's closing frame is a **chunk**, which is not the thing the native
/// route's `event: answer` carries. One shape per route, both of them whole.
#[test]
fn a_streaming_request_is_answered_in_the_standard_framing() {
    let mut world = World::new();
    let answer = chat(&mut world, ",\"stream\":true");

    assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
    assert!(
        answer.contains("Content-Type: text/event-stream"),
        "{answer}"
    );
    assert!(
        !answer.contains("event: "),
        "the standard shape names no events, and a client that switches on the name would see one \
         it has never heard of: {answer}"
    );
    assert!(
        answer.contains("\nid: 1\n"),
        "the outbox's deduplication key is still in the field an event stream has for it: {answer}"
    );

    let frames = data_frames(&answer);
    assert_eq!(
        frames.last().map(String::as_str),
        Some("[DONE]"),
        "the stream ends with the sentinel a client waits for: {answer}"
    );
    let Some(closing) = frames.iter().rev().nth(1) else {
        panic!("a stream carries a closing chunk before its sentinel: {answer}");
    };
    let closing = parse_json(closing, &GrammarLimits::strict()).expect("the closing chunk is JSON");
    assert_eq!(
        text_at(&closing, &["object"]).as_deref(),
        Some("chat.completion.chunk"),
        "{answer}"
    );
    assert_eq!(
        text_at(choice(&closing), &["finish_reason"]).as_deref(),
        Some("stop"),
        "{answer}"
    );
    assert!(
        closing.get("usage").is_some() && closing.get("tentaforge").is_some(),
        "the closing chunk carries the counts and the fields the shape has no home for, so a \
         streaming client is told what a non-streaming one is told: {answer}"
    );

    // The opening delta carries the role and no later one does: a client assembling a message reads
    // the role once.
    let deltas: Vec<JsonValue> = frames
        .iter()
        .filter(|frame| frame.as_str() != "[DONE]")
        .filter_map(|frame| parse_json(frame, &GrammarLimits::strict()).ok())
        .collect();
    let without_choice = deltas
        .iter()
        .filter(|chunk| {
            chunk
                .get("choices")
                .and_then(JsonValue::as_array)
                .and_then(<[JsonValue]>::first)
                .is_none()
        })
        .count();
    assert_eq!(
        without_choice, 0,
        "every frame in the stream carries a choice, so a client assembling the message never \
         reads a frame it has nowhere to put: {answer}"
    );
    let with_role = deltas
        .iter()
        .filter(|chunk| text_at(choice(chunk), &["delta", "role"]).is_some())
        .count();
    assert_eq!(
        with_role, 1,
        "exactly the opening delta names the role: {answer}"
    );
}

/// The stream and the single body say the same thing about the same run.
///
/// **Mutation caught:** a closing frame rendered from anything other than the `ChatCompletion` the
/// single body is rendered from. The deltas are reassembled the way a client reassembles them and
/// compared with the `content` of a non-streaming answer to the same request on the same entry.
#[test]
fn the_stream_and_the_single_body_agree_about_the_run() {
    let mut world = World::new();
    let streamed = chat(&mut world, ",\"stream\":true");
    let single = chat(&mut world, "");

    let assembled: String = data_frames(&streamed)
        .iter()
        .filter(|frame| frame.as_str() != "[DONE]")
        .filter_map(|frame| parse_json(frame, &GrammarLimits::strict()).ok())
        .filter_map(|chunk| text_at(choice(&chunk), &["delta", "content"]))
        .collect();

    let body = http_body(&single);
    assert_eq!(
        Some(assembled.as_str()),
        text_at(choice(&body), &["message", "content"]).as_deref(),
        "the deltas reassemble into the answer:\n{streamed}\n{single}"
    );

    let closing = data_frames(&streamed)
        .iter()
        .rev()
        .nth(1)
        .and_then(|frame| parse_json(frame, &GrammarLimits::strict()).ok())
        .expect("a closing chunk");
    assert_eq!(
        json_u64(
            closing.get("usage").expect("the stream's usage"),
            "completion_tokens"
        ),
        json_u64(
            body.get("usage").expect("the single body's usage"),
            "completion_tokens"
        ),
        "one run, one count:\n{streamed}\n{single}"
    );
    assert_eq!(
        text_at(
            closing.get("tentaforge").expect("the stream's extension"),
            &["measurement_point"]
        ),
        text_at(
            body.get("tentaforge").expect("the single body's extension"),
            &["measurement_point"]
        ),
        "one run, one measurement point:\n{streamed}\n{single}"
    );
}

/// On the standard route the body decides whether the answer streams, and the header does not.
///
/// **Mutation caught:** reusing `asks_for_event_stream` here. A client library that advertises
/// `Accept: text/event-stream` on every request while asking for `stream: false` would be handed a
/// stream it will not parse — and a client that asked for `stream: true` over a plain `Accept`
/// would be handed one object after a long silence. The native route is unmoved and still reads
/// `Accept`, because it has no such field.
#[test]
fn on_the_standard_route_the_body_decides_and_the_header_does_not() {
    let mut asked_not_to = World::new();
    let single = speak(
        &mut asked_not_to,
        "POST /v1/chat/completions",
        "Accept: text/event-stream\r\n",
        &standard_body(",\"stream\":false"),
    );
    assert!(
        single.contains("Content-Type: application/json"),
        "the field says no and the field is what the shape defines: {single}"
    );

    let mut asked_for_it = World::new();
    let streamed = speak(
        &mut asked_for_it,
        "POST /v1/chat/completions",
        "Accept: application/json\r\n",
        &standard_body(",\"stream\":true"),
    );
    assert!(
        streamed.contains("Content-Type: text/event-stream"),
        "the field says yes and the header is not consulted: {streamed}"
    );

    // And the native route is what it was: no field, and `Accept` decides.
    let mut native = World::new();
    let native_stream = speak(
        &mut native,
        "POST /v1/serve",
        "Accept: text/event-stream\r\n",
        &format!(
            "{{\"service\":\"generation\",\"model\":\"{MODEL}\",\
             \"messages\":[{{\"role\":\"user\",\"content\":\"Witaj\"}}]}}"
        ),
    );
    assert!(
        native_stream.contains("event: fragment"),
        "the native stream is unchanged: {native_stream}"
    );
    assert!(
        native_stream.contains("event: answer"),
        "the native stream still closes with the body a non-streaming client is given: \
         {native_stream}"
    );
}

// ---- stream_options ----------------------------------------------------------------------------

/// `include_usage: true` puts `"usage":null` on every frame of the stream and ends it with one
/// frame of no choices and the counts, before the sentinel.
///
/// **Mutation caught:** the usage frame missing, placed after the sentinel, carrying a choice, or
/// carrying counts that differ from the single body's; a frame without the `usage` key (a client
/// library types the field on every chunk); or the closing chunk still carrying the counts, which
/// would bill them twice for a client that adds up every frame that has them.
#[test]
fn include_usage_adds_one_usage_frame_and_nulls_the_others() {
    let mut world = World::new();
    let streamed = chat(
        &mut world,
        ",\"stream\":true,\"stream_options\":{\"include_usage\":true}",
    );
    let single = chat(&mut world, "");
    assert!(streamed.starts_with("HTTP/1.1 200 OK"), "{streamed}");

    let frames = data_frames(&streamed);
    assert_eq!(
        frames.last().map(String::as_str),
        Some("[DONE]"),
        "{streamed}"
    );
    let chunks: Vec<JsonValue> = frames
        .iter()
        .filter(|frame| frame.as_str() != "[DONE]")
        .map(|frame| parse_json(frame, &GrammarLimits::strict()).expect("a JSON chunk"))
        .collect();
    let (usage_frame, others) = chunks.split_last().expect("frames");
    assert!(others.len() >= 2, "content and a closing chunk: {streamed}");
    for chunk in others {
        assert!(
            field(chunk, &["usage"]).is_some_and(|usage| *usage == JsonValue::Null),
            "every frame but the last carries `\"usage\":null`: {streamed}"
        );
    }
    assert_eq!(
        text_at(choice(others.last().expect("closing")), &["finish_reason"]).as_deref(),
        Some("stop"),
        "the closing chunk still closes the choice: {streamed}"
    );
    assert!(
        usage_frame
            .get("choices")
            .and_then(JsonValue::as_array)
            .is_some_and(<[JsonValue]>::is_empty),
        "the usage frame has no choices: {streamed}"
    );
    assert_eq!(
        text_at(usage_frame, &["object"]).as_deref(),
        Some("chat.completion.chunk")
    );
    let usage = usage_frame.get("usage").expect("the usage frame's usage");
    let body_usage = http_body(&single);
    let body_usage = body_usage.get("usage").expect("the single body's usage");
    for key in ["prompt_tokens", "completion_tokens", "total_tokens"] {
        assert!(json_u64(usage, key).is_some(), "{key}: {streamed}");
        assert_eq!(json_u64(usage, key), json_u64(body_usage, key), "{key}");
    }
    assert_eq!(
        text_at(usage_frame, &["id"]),
        text_at(&others[0], &["id"]),
        "one answer, one id: {streamed}"
    );
}

/// Without the option, or with it false, the stream is the stream there was before the field
/// existed: no `"usage":null` anywhere, and the counts on the closing chunk.
///
/// **Mutation caught:** a `usage:null` slot written unconditionally, or an extra frame for
/// `include_usage: false`. Two fresh worlds, so both runs are request number one and the bytes are
/// comparable whole.
#[test]
fn a_stream_without_the_option_is_what_it_was() {
    let absent = chat(&mut World::new(), ",\"stream\":true");
    let off = chat(
        &mut World::new(),
        ",\"stream\":true,\"stream_options\":{\"include_usage\":false}",
    );
    assert_eq!(absent, off, "include_usage false changes nothing");
    assert!(!absent.contains("\"usage\":null"), "{absent}");
    let frames = data_frames(&absent);
    let closing = parse_json(&frames[frames.len() - 2], &GrammarLimits::strict()).expect("JSON");
    assert!(
        closing
            .get("usage")
            .is_some_and(|usage| json_u64(usage, "total_tokens").is_some()),
        "the closing chunk carries the counts, as it always has: {absent}"
    );
    assert!(
        closing
            .get("choices")
            .is_some_and(|c| c.as_array().is_some_and(|c| !c.is_empty()))
    );
}

/// `stream_options` is refused where it means nothing, and inside, by name, where it asks for
/// something this build does not do.
///
/// **Mutation caught:** reading the field and ignoring it on a non-stream (the shape's own server
/// answers `400`), accepting an unknown key, or accepting a non-boolean `include_usage`.
#[test]
fn stream_options_is_refused_where_it_has_no_meaning() {
    let refused = |extra: &str, param: &str| {
        let answer = chat(&mut World::new(), extra);
        assert!(answer.starts_with("HTTP/1.1 400"), "{extra}: {answer}");
        assert_eq!(
            text_at(&http_body(&answer), &["error", "param"]).as_deref(),
            Some(param),
            "{extra}: {answer}"
        );
    };
    refused(
        ",\"stream_options\":{\"include_usage\":true}",
        "stream_options",
    );
    refused(
        ",\"stream\":false,\"stream_options\":{\"include_usage\":true}",
        "stream_options",
    );
    refused(
        ",\"stream\":false,\"stream_options\":null",
        "stream_options",
    );
    refused(
        ",\"stream\":true,\"stream_options\":{\"include_usage\":true,\"continuous_usage_stats\":true}",
        "stream_options.continuous_usage_stats",
    );
    refused(
        ",\"stream\":true,\"stream_options\":{\"include_usage\":\"yes\"}",
        "stream_options.include_usage",
    );
    refused(",\"stream\":true,\"stream_options\":true", "stream_options");
    refused(",\"stream\":true,\"stream_options\":null", "stream_options");
}
