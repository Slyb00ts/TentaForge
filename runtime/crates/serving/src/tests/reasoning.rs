// =============================================================================
// File: tests/reasoning.rs
// Description: A thinking model says two things, and this is the proof that a client is handed
//              two things — over the entry, over the socket, and with the marker split in half.
// Example: cargo test -p tenta-serving reasoning
// =============================================================================

//! The rule these tests hold still is the one in `crate::reasoning`: a declared pair of markers, a
//! division that happens only when the prompt this request really sent ends inside the span, and
//! one definition of how much of a tail waits because it might still be a marker.
//!
//! The fixture template writes `role:content\n` for each turn, so a turn whose content ends with the
//! opening marker is how a prompt that opens a span is produced here — the same shape
//! `qwen38-27b-Q4_K_M.gguf`'s own template produces, and the evidence in
//! `evidence/TF-P02-022/` carries that one against the card.

use super::{World, credential};
use crate::entry::ServingOutcome;
use crate::fixture::{FixtureRuntime, FixtureTemplate, MODEL};
use crate::ports::{PromptText, PromptTurn};
use crate::reasoning::{ReasoningChannel, ReasoningSpan};
use crate::request::ServingRequest;
use crate::wire::{write_chat_chunk, write_fragment};

/// The markers this file declares everywhere, and the ones the frozen thinking model writes.
const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

fn thinking_span() -> ReasoningSpan {
    ReasoningSpan::declared(OPEN, CLOSE).expect("a two-marker span")
}

/// A request a world over [`FixtureTemplate::opening`] renders ending with the opening marker,
/// written by the template.
fn opening_request() -> ServingRequest {
    ServingRequest::generation(
        credential(),
        MODEL,
        vec![PromptTurn::of("user", "Ile to 2+2?")],
    )
}

/// A request whose rendered prompt opens nothing.
fn plain_request() -> ServingRequest {
    ServingRequest::generation(
        credential(),
        MODEL,
        vec![PromptTurn::of("user", "Ile to 2+2?")],
    )
}

/// A world whose model spells `entries` and emits `script`.
fn world_spelling(entries: &[&str], script: Vec<u32>) -> World {
    let mut world = World::new().declaring_reasoning(thinking_span());
    world.runtime = FixtureRuntime::spelling(entries, script);
    world
}

/// The same world, whose template writes the opening marker after the turns.
fn opening_world_spelling(entries: &[&str], script: Vec<u32>) -> World {
    let mut world = world_spelling(entries, script);
    world.template = FixtureTemplate::opening(OPEN);
    world
}

fn generated(outcome: ServingOutcome) -> Box<crate::entry::ServingAnswer> {
    match outcome {
        ServingOutcome::Generated(answer) => answer,
        ServingOutcome::Encoded(_) => panic!("a generation request produced an encoder answer"),
        ServingOutcome::Graph(_) => panic!("a generation request produced a tensor-graph answer"),
    }
}

// ---- the declaration itself -------------------------------------------------------------------

/// A span is two different non-empty markers, and everything else is refused by name.
///
/// **Mutation, `reasoning.rs`: drop the `open.is_empty() || close.is_empty()` guard.** An empty
/// closing marker matches at position zero of every answer, so every reply becomes empty and every
/// answer becomes thinking — the exact silent loss the declaration exists to prevent.
///
/// **Mutation, `reasoning.rs`: drop the `open == close` guard.** `parse("<think>,<think>")` is
/// accepted and the span closes on the marker that opened it.
#[test]
fn a_span_is_two_different_markers_or_it_is_refused() {
    assert!(
        !ReasoningSpan::parse("none")
            .expect("`none` parses")
            .is_declared()
    );
    let span = ReasoningSpan::parse("<think>,</think>").expect("two markers parse");
    assert_eq!(span.open(), Some(OPEN));
    assert_eq!(span.as_spec(), "<think>,</think>");

    for spec in [
        "",
        "<think>",
        "<think>,",
        ",</think>",
        "a,b,c",
        "<think>,<think>",
    ] {
        assert!(
            ReasoningSpan::parse(spec).is_err(),
            "`{spec}` was accepted as a reasoning span"
        );
    }
}

/// A declared span divides an answer only when the prompt really ended inside one.
///
/// **Mutation, `reasoning.rs`: make `opened_by` answer `true` whenever a span is declared.** A
/// prompt that never opened a span is divided anyway, so a reply that happens to contain the closing
/// marker as ordinary text loses everything before it.
#[test]
fn the_prompt_decides_whether_the_span_is_open() {
    let span = thinking_span();
    let markup = |text: &str| PromptText::markup(text);
    assert!(span.opened_by(&markup("user:Ile to 2+2?<think>")));
    // Trailing whitespace is framing: the template writes a newline after the marker.
    assert!(span.opened_by(&markup("user:Ile to 2+2?<think>\n")));
    assert!(!span.opened_by(&markup("user:Ile to 2+2?")));
    assert!(!span.opened_by(&markup("user:<think>x")));
    assert!(!ReasoningSpan::none().opened_by(&markup("user:<think>")));
}

/// **A client's turn that ends with the opener does not open the span** (ADR-0051): only the
/// template's markup does, so the answer of a request whose content ends `<think>` is not divided.
///
/// **Mutation, `reasoning.rs`: let `opened_by` read the whole text again.** The content-only
/// prompts answer `true`, and the request served below loses `licz` into the reasoning channel.
#[test]
fn a_client_s_text_ending_with_the_opener_does_not_open_the_span() {
    let span = thinking_span();
    assert!(!span.opened_by(&PromptText::content("Ile to 2+2?<think>")));
    let mut ends_in_content = PromptText::markup("user:");
    ends_in_content.push_content("Ile to 2+2?<think>");
    ends_in_content.push_markup("\n");
    assert!(!span.opened_by(&ends_in_content));
    // Half the opener in content and half in markup is not the template's opener either.
    let mut straddling = PromptText::markup("user:");
    straddling.push_content("x<thi");
    straddling.push_markup("nk>");
    assert!(!span.opened_by(&straddling));
    let mut by_template = PromptText::content("Ile to 2+2?");
    by_template.push_markup("<think>\n");
    assert!(span.opened_by(&by_template));

    // Through the entry: the content's `<think>` leaves the whole reply on the content channel.
    let mut world = world_spelling(&["licz", "</think>", "4", "<eos>"], vec![0, 1, 2, 3]);
    let answer = generated(
        world
            .serve(&ServingRequest::generation(
                credential(),
                MODEL,
                vec![PromptTurn::of("user", &format!("Ile to 2+2?{OPEN}"))],
            ))
            .expect("the run is served"),
    );
    assert!(
        answer.reasoning().is_empty(),
        "a client's opener divided the answer: {:?}",
        answer.reasoning()
    );
}

// ---- the split, including a marker cut in half ------------------------------------------------

/// The closing marker is found even when no single piece contains it.
///
/// **Mutation, `reasoning.rs`: make `next_end` answer the whole of `held` where a marker has only begun.** `</th` goes out as
/// thinking, the marker is never recognised, and the reply is never reached: the answer is entirely thinking and `content` is
/// empty.
#[test]
fn a_marker_split_across_three_pieces_is_still_the_marker() {
    let span = thinking_span();
    let mut split = span.splitter(true);
    // Nothing yet: every one of these could still be the beginning of the marker.
    assert_eq!(
        split.push("licz"),
        vec![(ReasoningChannel::Reasoning, "licz".to_owned())]
    );
    assert_eq!(split.push("</"), Vec::new());
    assert_eq!(split.push("th"), Vec::new());
    assert!(split.is_open());
    // The piece that completes it carries the reply behind it.
    assert_eq!(
        split.push("ink>4"),
        vec![(ReasoningChannel::Content, "4".to_owned())]
    );
    assert!(!split.is_open());
    // After the span, everything is reply and nothing is held.
    assert_eq!(
        split.push(" i koniec"),
        vec![(ReasoningChannel::Content, " i koniec".to_owned())]
    );
    assert_eq!(split.finish(), Vec::new());
}

/// A run that ends before the model left its reasoning has no reply, and says so.
///
/// **Mutation, `reasoning.rs`: make `finish` return the tail on `ReasoningChannel::Content`.** A run
/// cut off inside `</thi` presents five characters of a half-written marker as the model's answer.
#[test]
fn a_run_that_never_closed_the_span_is_all_thinking() {
    let mut split = thinking_span().splitter(true);
    assert_eq!(
        split.push("licz"),
        vec![(ReasoningChannel::Reasoning, "licz".to_owned())]
    );
    assert_eq!(split.push("</thi"), Vec::new());
    assert_eq!(
        split.finish(),
        vec![(ReasoningChannel::Reasoning, "</thi".to_owned())]
    );
}

/// With no span, the splitter hands everything on unchanged and holds nothing.
///
/// **Mutation, `reasoning.rs`: in `splitter`, ignore `opened` and always take the closing marker.**
/// A deployment that declared a span divides the answer of a request whose prompt never opened one.
#[test]
fn nothing_declared_means_nothing_divided() {
    for splitter in [
        &mut ReasoningSpan::none().splitter(true),
        &mut thinking_span().splitter(false),
    ] {
        assert_eq!(
            splitter.push("a</think>b"),
            vec![(ReasoningChannel::Content, "a</think>b".to_owned())]
        );
        assert!(!splitter.is_open());
        assert_eq!(splitter.finish(), Vec::new());
    }
}

// ---- through the entry --------------------------------------------------------------------

/// The entry divides one run's answer, and the two halves are the run's text with the marker gone.
///
/// **Mutation, `entry.rs`: in `generate`, leave `answer.text` as the flow's own text.** The answer
/// carries the thinking, the marker and the reply in `text()`, which is the state this round exists
/// to end, and `reasoning()` disagrees with it.
#[test]
fn the_entry_divides_the_answer_at_the_marker() {
    let mut world = opening_world_spelling(&["licz", "</think>", "4", "<eos>"], vec![0, 1, 2, 3]);
    let answer = generated(world.serve(&opening_request()).expect("the run is served"));
    assert_eq!(answer.reasoning(), "licz");
    assert_eq!(answer.text(), "4");
    assert!(answer.has_reasoning());
    // Nothing was invented and nothing was lost: the two halves plus the marker are the run.
    assert_eq!(
        format!("{}{CLOSE}{}", answer.reasoning(), answer.text()),
        "licz</think>4"
    );
}

/// The same run, with the marker arriving in pieces no one of which is a marker.
#[test]
fn the_entry_divides_a_marker_that_arrived_in_pieces() {
    let mut world =
        opening_world_spelling(&["licz", "</", "think", ">4", "<eos>"], vec![0, 1, 2, 3]);
    let answer = generated(world.serve(&opening_request()).expect("the run is served"));
    assert_eq!(
        (answer.reasoning(), answer.text()),
        ("licz", "4"),
        "tokens={:?}",
        answer.committed_tokens()
    );
}

/// A request whose prompt opened no span is not divided, whatever the deployment declared.
#[test]
fn a_prompt_that_opened_nothing_is_answered_whole() {
    let mut world = world_spelling(&["licz", "</think>", "4", "<eos>"], vec![0, 1, 2, 3]);
    let answer = generated(world.serve(&plain_request()).expect("the run is served"));
    assert_eq!(answer.reasoning(), "");
    assert_eq!(answer.text(), "licz</think>4");
    assert!(!answer.has_reasoning());
}

// ---- what reaches a client -------------------------------------------------------------------

/// The field is absent when there is nothing to put in it, and present when there is.
///
/// **Mutation, `wire.rs`: make `reasoning_field` return `,"reasoning_content":""` for empty
/// reasoning.** Every answer of every model that does not think grows a field saying it thought
/// about nothing, and a client showing the field shows an empty box on every reply.
#[test]
fn the_reasoning_field_is_absent_rather_than_empty() {
    let without = write_chat_chunk(1, MODEL, 7, "", "4", true, false);
    assert!(
        !without.contains("reasoning_content"),
        "a chunk with no thinking named the field: {without}"
    );
    let with = write_chat_chunk(1, MODEL, 7, "licz", "4", false, false);
    assert!(
        with.contains("\"reasoning_content\":\"licz\""),
        "a chunk with thinking did not carry it: {with}"
    );
    // The native dialect answers on the same name, so one client reading both is told one thing.
    assert!(!write_fragment(1, 1, "", "4").contains("reasoning_content"));
    assert!(write_fragment(1, 1, "licz", "4").contains("\"reasoning_content\":\"licz\""));
}

/// What the deliveries carried and what the answer says are the same division.
///
/// **This is the test the design exists for.** The two divisions are made independently — one
/// delivery at a time by `SplittingTransport`, and once over the whole run by the entry — so a
/// streaming client and a non-streaming client are told the same thing about the same run *because
/// the rule is one rule*, not because one was copied from the other.
///
/// **Mutation, `entry.rs`: build the answer's splitter with `true` instead of `reasoning_open`.**
/// The two divisions disagree on a request whose prompt opened nothing: the deliveries carry the
/// whole text as reply and the answer calls the part before the marker thinking.
///
/// **Mutation, `transport.rs`: in `SplittingTransport::send`, feed `delivery.text()` to the
/// splitter and forward the original delivery unchanged.** The stream carries the marker and the
/// thinking as ordinary content while the answer divides them.
#[test]
fn the_deliveries_and_the_answer_divide_the_run_the_same_way() {
    for (entries, script) in [
        (vec!["licz", "</think>", "4", "<eos>"], vec![0_u32, 1, 2, 3]),
        (vec!["licz", "</", "think", ">4", "<eos>"], vec![0, 1, 2, 3]),
    ] {
        let mut world = opening_world_spelling(&entries, script);
        let (outcome, transport) = world.serve_collecting(&opening_request());
        let answer = generated(outcome.expect("the run is served"));
        assert_eq!(
            (transport.reasoning(), transport.text()),
            (answer.reasoning().to_owned(), answer.text().to_owned()),
            "the deliveries and the answer divided {entries:?} differently"
        );
    }
}

// ---- markers that are tokens -------------------------------------------------------------------

/// NemoChonk Nano's span over a vocabulary that holds its markers as `held`.
fn nano_span(held: &[&str]) -> ReasoningSpan {
    ReasoningSpan::declared("[THINK]", "[/THINK]")
        .expect("a span")
        .with_tokens(|marker| held.contains(&marker))
}

/// What each piece hands over, thinking and reply, and at last the end of the answer.
fn piece_by_piece(span: &ReasoningSpan, opened: bool, pieces: &[&str]) -> Vec<(String, String)> {
    let mut splitter = span.splitter(opened);
    let divided = |pieces| {
        let mut answer = crate::reasoning::SplitAnswer::default();
        answer.take(pieces);
        (answer.reasoning().to_owned(), answer.content().to_owned())
    };
    let mut said: Vec<_> = pieces.iter().map(|p| divided(splitter.push(p))).collect();
    said.push(divided(splitter.finish()));
    said
}

/// **A bracket the model writes waits for nothing where the marker is one token** (NemoChonk Nano on two R9700s, 32 clients,
/// 2026-12-26: each `[` of the thinking stood back until the next token, 172 ms where every other gap was at most 91): `[`
/// and `[/` go out with the piece that carries them, in the thinking, behind it and as an answer's first word; the token ends
/// the thinking, and the marker spelled in ordinary tokens is text. Where the vocabulary holds no such token, the text is held
/// and read as it was.
///
/// **Mutations caught:** the tokens left out of what is held; a token read by its text; a marker that is no token read as one.
#[test]
fn a_bracket_waits_for_nothing_where_the_marker_is_a_token() {
    let tokens = nano_span(&["[THINK]", "[/THINK]"]);
    let thought = [
        "See ", "[", "session", " [/", "x", "[/", "TH", "INK", "]", "[/THINK]", "\n", "So ", "[",
        "1]",
    ];
    let said = piece_by_piece(&tokens, true, &thought);
    for (piece, said) in thought[..9].iter().zip(&said) {
        assert_eq!(*said, ((*piece).to_owned(), String::new()), "{piece:?}");
    }
    let reply = ["", "", "So ", "[", "1]", ""];
    for (piece, said) in reply.iter().zip(&said[9..]) {
        assert_eq!(*said, (String::new(), (*piece).to_owned()), "{piece:?}");
    }
    // an answer whose prompt opened nothing: the token opens the thinking, a bracket or the marker spelled out does not
    for (pieces, thinking, reply) in [
        (&["\n", "[THINK]", "a", "[/THINK]", "b"][..], "a", "b"),
        (&["[", "1]"], "", "[1]"),
        (&["[TH", "INK]", "a"], "", "[THINK]a"),
    ] {
        let said = piece_by_piece(&tokens, false, pieces);
        let whole = (
            said.iter().map(|part| part.0.as_str()).collect::<String>(),
            said.iter().map(|part| part.1.as_str()).collect::<String>(),
        );
        assert_eq!(whole, (thinking.to_owned(), reply.to_owned()), "{pieces:?}");
    }
    assert_eq!(piece_by_piece(&tokens, false, &["["])[0].1, "[");
    // several tokens: held until what follows says what it is
    let text = nano_span(&[]);
    let said = piece_by_piece(&text, true, &["a", "[", "b", "[/", "THINK", "]c"]);
    let said: Vec<_> = said.iter().map(|(t, r)| (t.as_str(), r.as_str())).collect();
    assert_eq!(
        said,
        [
            ("a", ""),
            ("", ""),
            ("[b", ""),
            ("", ""),
            ("", ""),
            ("", "c"),
            ("", "")
        ]
    );
}

/// **Gemma's and Muse Glimmer's channels are read by their tokens too**, the text around them by its spelling: a `<` of the
/// thinking goes out at once, a newline that may end the thought waits, and a header's words wait for its token.
///
/// **Mutation caught:** a marker with a token inside it held as if its beginning could be spelled.
#[test]
fn channels_are_divided_by_their_tokens() {
    let gemma = ReasoningSpan::gemma().with_tokens(|_| true);
    let pieces = [
        "<|channel>",
        "thought",
        "\n",
        "a",
        " <",
        "b",
        "\n",
        "<channel|>",
        "It ",
        "<",
        "is",
    ];
    let said = piece_by_piece(&gemma, false, &pieces);
    let said: Vec<_> = said.iter().map(|(t, r)| (t.as_str(), r.as_str())).collect();
    assert_eq!(
        said[..7],
        [
            ("", ""),
            ("", ""),
            ("", ""),
            ("a", ""),
            (" <", ""),
            ("b", ""),
            ("", "")
        ]
    );
    assert_eq!(
        said[7..],
        [("", ""), ("", "It "), ("", "<"), ("", "is"), ("", "")]
    );

    let muse = ReasoningSpan::muse_glimmer().with_tokens(|_| true);
    let pieces = [
        " to",
        "=self",
        "<|message|>",
        "a",
        "<",
        "|eom",
        "<|eom|>",
        "<|start|>",
        "assistant",
        " to",
        "=user",
        "<|message|>",
        "b",
    ];
    let said = piece_by_piece(&muse, false, &pieces);
    let said: Vec<_> = said.iter().map(|(t, r)| (t.as_str(), r.as_str())).collect();
    assert_eq!(
        said[..6],
        [
            ("", ""),
            ("", ""),
            ("", ""),
            ("a", ""),
            ("<", ""),
            ("|eom", "")
        ]
    );
    assert_eq!(said[12], ("", "b"));
    assert!(said[6..12].iter().all(|part| *part == ("", "")), "{said:?}");
}

/// **The stream and the single body divide a run at the marker's token alike, beside stop strings too**: a stop string that a
/// marker's end could begin holds that end back, so the marker is read by its text there, and a stop string ends the answer
/// where it did.
///
/// **Mutation caught:** the tokens kept beside such a stop string: the whole answer is thinking.
#[test]
fn a_token_marker_divides_the_stream_and_the_answer_alike() {
    let entries = ["a [", "[/THINK]", "4 ]end", "<eos>"];
    for (stop, reply) in [
        (Vec::new(), "4 ]end"),
        (vec!["end".to_owned()], "4 ]"),
        (vec!["]end".to_owned()], "4 "),
        (vec!["]4 ]e".to_owned()], ""),
    ] {
        let mut world = World::new().declaring_reasoning(nano_span(&["[THINK]", "[/THINK]"]));
        world.runtime = FixtureRuntime::spelling(&entries, vec![0_u32, 1, 2, 3]);
        world.template = FixtureTemplate::opening("[THINK]");
        let request = opening_request().with_stop(stop.clone());
        let (outcome, transport) = world.serve_collecting(&request);
        let answer = generated(outcome.expect("the run is served"));
        let divided = (answer.reasoning().to_owned(), answer.text().to_owned());
        let streamed = (
            transport.reasoning() + answer.reasoning_tail(),
            transport.text() + answer.content_tail(),
        );
        assert_eq!(streamed, divided, "{stop:?}");
        if !reply.is_empty() {
            assert_eq!(divided, ("a [".to_owned(), reply.to_owned()), "{stop:?}");
        }
    }
}

// ---- function calls in a stream ----------------------------------------------------------------

/// A reply that contains a call, delivered in awkward pieces through the real chat-completions
/// stream transport, becomes content frames, one `tool_calls` frame and nothing of the tag.
#[test]
fn a_stream_turns_a_split_call_into_one_tool_calls_delta() {
    use crate::reasoning::AnswerSplitter;
    use crate::stream::EventStreamTransport;
    use crate::tool_calls::{CallForm, CallFormat, ToolSchemas};
    use crate::transport::SplittingTransport;
    use tenta_core_types::RequestId;
    use tenta_request_runtime::OutputSequence;
    use tenta_request_runtime::dispatch::{Delivery, OutputTransport};
    use tenta_templates::TemplateData::{Map, Text};

    let tool = Map(vec![
        ("type".to_owned(), Text("function".to_owned())),
        (
            "function".to_owned(),
            Map(vec![("name".to_owned(), Text("get_weather".to_owned()))]),
        ),
    ]);
    let mut sink: Vec<u8> = Vec::new();
    let mut started = false;
    let pieces = [
        "Checking",
        ".\n\n<tool_",
        "call>\n<function=get_weather>\n<param",
        "eter=city>\nOslo\n</parameter>\n</function>\n</tool_",
        "call>",
    ];
    {
        let mut stream = EventStreamTransport::chat_completions(&mut sink, &mut started, "m", 1);
        let calls = ToolSchemas::of(&[tool], &CallFormat::of(CallForm::Qwen), &[]).reader();
        let splitter = AnswerSplitter::new(ReasoningSpan::none().splitter(false), calls);
        let mut transport = SplittingTransport::around(&mut stream, splitter);
        for (at, piece) in pieces.iter().enumerate() {
            let delivery = Delivery::of(
                RequestId::new(7).expect("request"),
                OutputSequence::new(at as u64 + 1).expect("sequence"),
                (*piece).to_owned(),
            );
            transport.send(&delivery);
        }
    }
    let text = String::from_utf8(sink).expect("utf-8");
    assert!(
        !text.contains("<tool_call>") && !text.contains("<function="),
        "{text}"
    );
    let deltas: Vec<&str> = text
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    let calls: Vec<&&str> = deltas
        .iter()
        .filter(|d| d.contains("\"tool_calls\""))
        .collect();
    assert_eq!(calls.len(), 1, "{text}");
    assert!(
        calls[0].contains("\"index\":0,\"id\":\"call_7_0\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}"),
        "{}",
        calls[0]
    );
    let content: String = deltas
        .iter()
        .filter(|d| !d.contains("\"tool_calls\""))
        .filter_map(|d| d.split("\"content\":\"").nth(1))
        .map(|rest| rest.split('"').next().unwrap_or(""))
        .collect();
    assert_eq!(content.replace("\\n", "").trim(), "Checking.");
}

/// **Muse Glimmer's answer on the Apple GPU's first served request** (meta's INT4 Q4_K GGUF, a low-effort question,
/// 2026-12-19): one thinking message, then the reply.
const GLIMMER_SERVED: &str = " to=self<|message|>What is capital of France? Answer in one sentence.\n\nWe need answer \
     in one sentence. Probably \"The capital of France is Paris.\"\n\nThat's one sentence.\n\nProbably trick? No.\n\nJust \
     answer.\n\nEnsure one sentence.<|eom|><|start|>assistant to=user<|message|>The capital of France is Paris.";

/// A Muse Glimmer span's split of `pieces`, fed in order, then finished.
fn glimmer_split(pieces: &[&str]) -> crate::reasoning::SplitAnswer {
    let span =
        ReasoningSpan::parse(crate::reasoning::REASONING_SPEC_MUSE_GLIMMER).expect("the form");
    let mut splitter = span.splitter(false);
    let mut answer = crate::reasoning::SplitAnswer::default();
    for piece in pieces {
        answer.take(splitter.push(piece));
    }
    answer.take(splitter.finish());
    answer
}

/// **Muse Glimmer's channels are split, whole and at every cut** (TF-P02-141): the served answer's thinking message
/// is reasoning and its reply is content, the headers and `<|eom|><|start|>assistant` dropped; the same split for the
/// answer fed whole, a character at a time, and cut once at every byte (a marker straddling any two pieces), so the
/// streamed road and the whole answer agree; the spec writes itself back by name.
///
/// **Mutation caught:** the reply header kept in the content, the close not decided again (the reply's header lands in
/// the content), a header's prefix not held (a piece of `to=` leaks into the content).
#[test]
fn muse_glimmer_s_channels_divide_its_answer_at_every_cut() {
    let thinking = "What is capital of France? Answer in one sentence.\n\nWe need answer in one sentence. Probably \
                    \"The capital of France is Paris.\"\n\nThat's one sentence.\n\nProbably trick? No.\n\nJust \
                    answer.\n\nEnsure one sentence.";
    let reply = "The capital of France is Paris.";
    let whole = glimmer_split(&[GLIMMER_SERVED]);
    assert_eq!((whole.reasoning(), whole.content()), (thinking, reply));
    let characters: Vec<String> = GLIMMER_SERVED.chars().map(String::from).collect();
    let by_character = glimmer_split(&characters.iter().map(String::as_str).collect::<Vec<_>>());
    assert_eq!(by_character, whole, "a character at a time");
    for (at, _) in GLIMMER_SERVED.char_indices().skip(1) {
        let (head, tail) = GLIMMER_SERVED.split_at(at);
        assert_eq!(glimmer_split(&[head, tail]), whole, "cut at byte {at}");
    }
    assert_eq!(
        ReasoningSpan::parse("muse-glimmer")
            .expect("the form")
            .as_spec(),
        "muse-glimmer"
    );
}

/// **A reply with no thinking message** (a low effort's answer, llama.cpp's `muse-glimmer` parser test): the header,
/// with its recipient or without, is dropped and the rest is content, as written; nothing lands on the reasoning
/// channel.
#[test]
fn a_muse_glimmer_reply_with_no_thinking_is_all_content() {
    for answer in [
        " to=user<|message|>Hello, world!\nWhat's up?",
        "<|message|>Hello, world!\nWhat's up?",
    ] {
        let split = glimmer_split(&[answer]);
        assert_eq!(split.content(), "Hello, world!\nWhat's up?", "{answer:?}");
        assert!(!split.has_reasoning(), "{answer:?}");
        let mut pieces: Vec<&str> = Vec::new();
        let mut rest = answer;
        while !rest.is_empty() {
            let at = rest.char_indices().nth(3).map_or(rest.len(), |(at, _)| at);
            let (head, tail) = rest.split_at(at);
            pieces.push(head);
            rest = tail;
        }
        assert_eq!(
            glimmer_split(&pieces),
            split,
            "{answer:?} in pieces of three"
        );
    }
}

/// **Two thinking messages, then the reply**: each message's thinking is reasoning, in order, the headers between them
/// dropped; a run cut off inside a thinking message is all thinking, and an answer that opens no message the form names
/// (a tool's recipient, no tools served) is content, whole.
#[test]
fn muse_glimmer_s_thinking_messages_are_all_reasoning() {
    let split = glimmer_split(&[
        " to=self<|message|>First.<|eom|><|start|>assistant to=self<|message|>Second.",
        "<|eom|><|start|>assistant to=user<|message|>Done.",
    ]);
    assert_eq!(
        (split.reasoning(), split.content()),
        ("First.Second.", "Done.")
    );
    let cut = glimmer_split(&[" to=self<|message|>Still thinking<|eo"]);
    assert_eq!((cut.reasoning(), cut.content()), ("Still thinking<|eo", ""));
    let tool = " to=special_function<|message|><atem:function_calls>";
    let split = glimmer_split(&[tool]);
    assert_eq!((split.reasoning(), split.content()), ("", tool));
}

/// **A reply before the calls, and a second reply behind them, are the reply**: Muse Glimmer says to `commentary` what it
/// says beside its calls, and each message's header and end are framing; two replies stand a blank line apart.
#[test]
fn muse_glimmer_s_replies_beside_its_calls_are_content() {
    let split = glimmer_split(&[
        " to=self<|message|>A.<|eom|><|start|>assistant to=commentary<|message|>I look.<|eom|><|start|>assistant \
         to=now<|message|>CALL<|eom|><|start|>assistant to=user<|message|>Done.",
    ]);
    assert_eq!(
        (split.reasoning(), split.content()),
        ("A.", "I look. to=now<|message|>CALL\n\nDone.")
    );
}

/// What Gemma's thought channel divides `pieces` into, the channel open where `opened`.
fn gemma_split(opened: bool, pieces: &[&str]) -> (String, String) {
    let span = ReasoningSpan::parse(crate::reasoning::REASONING_SPEC_GEMMA).expect("the form");
    let mut splitter = span.splitter(opened);
    let mut answer = crate::reasoning::SplitAnswer::default();
    for piece in pieces {
        answer.take(splitter.push(piece));
    }
    answer.take(splitter.finish());
    (answer.reasoning().to_owned(), answer.content().to_owned())
}

/// **Gemma's thought channel is divided from its reply**, whole and cut at every byte, whether the model opens it or the
/// template did: the newlines the template writes around a thought are framing, an empty thought is none, the model may
/// think again behind its first words, and an answer cut inside a thought is all thinking.
///
/// **Mutation caught:** the channel read as a pair of markers (its newlines stay in the reasoning, so an answer sent back
/// renders two of each), or left undeclared, as it was until 2026-12-25: a client read `<|channel>thought` in the reply.
#[test]
fn gemma_s_thought_channel_divides_its_answer_at_every_cut() {
    for (opened, answer, reasoning, content) in [
        (
            false,
            "<|channel>thought\nTwo.\n\nBoth.\n<channel|>It is so.",
            "Two.\n\nBoth.",
            "It is so.",
        ),
        (
            false,
            "<|channel>thought\n<channel|>It is so.",
            "",
            "It is so.",
        ),
        (true, "Two.\n<channel|>It is so.", "Two.", "It is so."),
        (true, "Two.<channel|>\n\nIt is so.", "Two.", "It is so."),
        (false, "It is <so>, <|chan.", "", "It is <so>, <|chan."),
        (
            false,
            "<|channel>thought\nOne.\n<channel|>First. <|channel>thought\nTwo.\n<channel|>Second.",
            "One.Two.",
            "First. Second.",
        ),
        (
            false,
            "<|channel>thought\nStill thinking\n<chan",
            "Still thinking\n<chan",
            "",
        ),
    ] {
        let expected = (reasoning.to_owned(), content.to_owned());
        assert_eq!(gemma_split(opened, &[answer]), expected, "{answer:?}");
        for (at, _) in answer.char_indices().skip(1) {
            let (head, tail) = answer.split_at(at);
            assert_eq!(
                gemma_split(opened, &[head, tail]),
                expected,
                "{answer:?} cut at {at}"
            );
        }
        let characters: Vec<String> = answer.chars().map(String::from).collect();
        let characters: Vec<&str> = characters.iter().map(String::as_str).collect();
        assert_eq!(gemma_split(opened, &characters), expected, "{answer:?}");
    }
}

/// **A call written inside the thinking stays thinking**, and the one behind it is a call; one in an answer that stops
/// inside a call is text, on the frame that closes a stream as in the single body.
#[test]
fn a_call_inside_the_thinking_is_thinking() {
    use crate::reasoning::{AnswerSplitter, SplitAnswer};
    use crate::tool_calls::{CallForm, CallFormat, ToolSchemas};
    use tenta_templates::TemplateData::{Map, Text};
    let name = ("name".to_owned(), Text("now".to_owned()));
    let tool = Map(vec![("function".to_owned(), Map(vec![name]))]);
    let call = "<|tool_call>call:now{}<tool_call|>";
    let schemas = ToolSchemas::of(&[tool], &CallFormat::of(CallForm::Gemma), &[]);
    let mut splitter =
        AnswerSplitter::new(ReasoningSpan::gemma().splitter(false), schemas.reader());
    let mut answer = SplitAnswer::default();
    for piece in [
        "<|channel>thought\n",
        call,
        "\n<channel|>",
        call,
        "<|tool_call>call:n",
    ] {
        answer.join(splitter.push(piece));
    }
    let tail = splitter.finish(true);
    assert_eq!(tail.content(), "<|tool_call>call:n");
    assert_eq!((answer.reasoning(), answer.content()), (call, ""));
    assert_eq!(answer.calls().len(), 1);
}
