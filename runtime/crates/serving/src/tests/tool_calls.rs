// =============================================================================
// File: tests/tool_calls.rs
// Description: A model's function calls read out of its answer, in each form this build knows: whatever the pieces they
//              arrive in, whatever stands inside a string, and what is no call left as the text it is.
// Example: cargo test -p tenta-serving --features fixture tool_calls
// =============================================================================

use super::tool_requests::{bundle, carried};
use super::{ConcurrentWorld, ScriptedSteps, World, clock, credential, run_one, share_words};
use crate::entry::ServingOutcome;
use crate::error::ServingResult;
use crate::fixture::{FixtureEncoder, FixtureRuntime, MODEL};
use crate::ports::{InstalledPorts, PromptEncoder, PromptText};
use crate::reasoning::{AnswerSplitter, ReasoningSpan, SplitAnswer};
use crate::stream::{EventStreamTransport, finish_seated};
use crate::template::ModelDeclaredTemplate;
use crate::tool_calls::{CallForm, CallFormat, ForcedCall, StreamPiece, ToolSchemas};
use crate::wire::WireDialect;
use tenta_structured_output::json::{JsonValue, parse_json};
use tenta_structured_output::limits::GrammarLimits;
use tenta_templates::TemplateData;

const FORMS: [CallForm; 4] = [
    CallForm::Qwen,
    CallForm::Gemma,
    CallForm::Mistral,
    CallForm::MuseGlimmer,
];

/// The functions every test here declares.
fn tools() -> Vec<TemplateData> {
    let body = format!(
        r##"{{"model":"{MODEL}","messages":[{{"role":"user","content":"x"}}],"tools":[
        {{"type":"function","function":{{"name":"get_weather","parameters":{{"type":"object","properties":{{
            "city":{{"type":"string"}},"days":{{"type":"integer"}},"metric":{{"type":"boolean"}},"place":{{"type":"object"}},
            "hours":{{"type":"array"}},"id":{{"type":"integer"}},"note":{{"type":["string","null"]}},
            "zone":{{"anyOf":[{{"type":"string"}},{{"type":"null"}}]}},"kind":{{"enum":["a","b"]}},"free":{{}},
            "named":{{"$ref":"#/$defs/name"}}}},"$defs":{{"name":{{"type":"string"}}}}}}}}}},
        {{"type":"function","function":{{"name":"now"}}}}]}}"##
    );
    let request = carried(&body).expect("a request that declares two functions");
    request.tools().to_vec()
}

/// The declared functions called in `form`, its markers the vocabulary's tokens or read by their text.
fn schemas(form: CallForm, tokens: bool) -> ToolSchemas {
    ToolSchemas::of(&tools(), &CallFormat::of(form).with_tokens(|_| tokens), &[])
}

/// The reply text and the calls, a name and its arguments each, of an answer that arrives in `pieces`.
fn read<P: AsRef<str>>(
    schemas: &ToolSchemas,
    pieces: impl IntoIterator<Item = P>,
) -> (String, Vec<(String, String)>) {
    let mut reader = schemas.reader().expect("functions and a form");
    let (mut content, mut calls) = (String::new(), Vec::new());
    for piece in pieces {
        for found in reader.push(piece.as_ref()) {
            match found {
                StreamPiece::Content(text) => content.push_str(&text),
                StreamPiece::Call(call, _) => calls.push((call.name, call.arguments)),
            }
        }
    }
    content.push_str(&reader.finish());
    (content, calls)
}

/// `form`'s own markers, the longest first.
fn markers(form: CallForm) -> &'static [&'static str] {
    match form {
        CallForm::Qwen | CallForm::Hermes => &["</tool_call>", "<tool_call>"],
        CallForm::Gemma => &["<|tool_call>", "<tool_call|>", "<|\"|>"],
        CallForm::Mistral => &["[TOOL_CALLS]", "[ARGS]"],
        CallForm::MuseGlimmer => &["<|message|>"],
    }
}

/// `text` a character a piece, but a marker that stands behind a `\u{1}` one piece of its own, the mark dropped: what a
/// model writes where the vocabulary holds the marker.
fn token_pieces(form: CallForm, text: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    for (at, part) in text.split('\u{1}').enumerate() {
        let marker = markers(form)
            .iter()
            .find(|m| at > 0 && part.starts_with(**m));
        let head = marker.map_or(0, |marker| marker.len());
        pieces.extend((head > 0).then(|| part[..head].to_owned()));
        pieces.extend(part[head..].chars().map(String::from));
    }
    pieces
}

/// One answer in each form: a sentence, a call of every kind of argument and a call of none, each marker behind a
/// `\u{1}`; `city` is the text of one argument.
fn answer(form: CallForm, city: &str) -> String {
    match form {
        CallForm::Qwen | CallForm::Hermes => format!(
            "Let me look.\n\n\u{1}<tool_call>\n<function=get_weather>\n<parameter=city>\n{city}\n</parameter>\n\
             <parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n\
             <parameter=place>\n{{\"lat\": 52.4, \"lon\": 16.0}}\n</parameter>\n<parameter=hours>\n[9, 12]\n</parameter>\n\
             <parameter=id>\n900719925474099312\n</parameter>\n<parameter=note>\nnull\n</parameter>\n\
             </function>\n\u{1}</tool_call>\n\u{1}<tool_call>\n<function=now>\n</function>\n\u{1}</tool_call>"
        ),
        CallForm::Gemma => format!(
            "Let me look.\n\n\u{1}<|tool_call>call:get_weather{{city:\u{1}<|\"|>{city}\u{1}<|\"|>,days:3,metric:true,\
             place:{{lat:52.4,lon:16.0}},hours:[9,12],id:900719925474099312,note:null}}\u{1}<tool_call|>\
             \u{1}<|tool_call>call:now{{}}\u{1}<tool_call|>"
        ),
        CallForm::Mistral => {
            let city = city.replace('"', "\\\"").replace('\n', "\\n");
            format!(
                "Let me look.\n\n\u{1}[TOOL_CALLS]get_weather\u{1}[ARGS]{{\"city\": \"{city}\", \"days\": 3, \"metric\": true, \
                 \"place\": {{\"lat\": 52.4, \"lon\": 16.0}}, \"hours\": [9, 12], \"id\": 900719925474099312, \
                 \"note\": null}}\u{1}[TOOL_CALLS]now\u{1}[ARGS]{{}}"
            )
        }
        CallForm::MuseGlimmer => format!(
            "Let me look.\n\n to=get_weather\u{1}<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">{city}</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n\
             <atem:parameter name=\"metric\">true</atem:parameter>\n\
             <atem:parameter name=\"place\">{{\"lat\": 52.4, \"lon\": 16.0}}</atem:parameter>\n\
             <atem:parameter name=\"hours\">[9, 12]</atem:parameter>\n\
             <atem:parameter name=\"id\">900719925474099312</atem:parameter>\n\
             <atem:parameter name=\"note\">null</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\
             to=now\u{1}<|message|><atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n</atem:function_calls>"
        ),
    }
}

/// What [`answer`]'s calls are, whatever the form.
fn expected(city: &str) -> Vec<(String, String)> {
    let city = city.replace('"', "\\\"").replace('\n', "\\n");
    let weather = format!(
        "{{\"city\":\"{city}\",\"days\":3,\"metric\":true,\"place\":{{\"lat\":52.4,\"lon\":16.0}},\"hours\":[9,12],\
         \"id\":900719925474099312,\"note\":null}}"
    );
    vec![
        ("get_weather".to_owned(), weather),
        ("now".to_owned(), "{}".to_owned()),
    ]
}

/// A name with quotes, a line break, letters past ASCII and the braces of a JSON object.
const CITY: &str = "Poznań \"Old Town\"\n{North}, 東京";

/// **Every form's calls are the same calls, however the answer arrives**: whole, cut in two at every byte, a character a
/// piece, and with the markers the vocabulary's tokens. The sentence before them is the reply; every number keeps its
/// digits, and a string its quotes, line breaks and letters.
///
/// **Mutations.** Search for the closing marker from the text's end on, hold no beginning of an opener back, or hand an
/// integer on through an `f64`: each fails here.
#[test]
fn a_call_is_read_whatever_the_pieces_it_arrives_in() {
    for form in FORMS {
        let marked = answer(form, CITY);
        let text = marked.replace('\u{1}', "");
        let by_text = schemas(form, false);
        let whole = read(&by_text, [&text]);
        assert_eq!(whole.0.trim(), "Let me look.", "{form:?}");
        assert_eq!(whole.1, expected(CITY), "{form:?}");
        for (at, _) in text.char_indices().skip(1) {
            let (head, tail) = text.split_at(at);
            assert_eq!(read(&by_text, [head, tail]), whole, "{form:?} cut at {at}");
        }
        let characters = || text.chars().map(String::from);
        assert_eq!(read(&by_text, characters()), whole, "{form:?}");
        let by_token = schemas(form, true);
        assert_eq!(
            read(&by_token, token_pieces(form, &marked)),
            whole,
            "{form:?}"
        );
        // the model spells the same text without one of its tokens: it talks about a call and makes none
        let spelled = read(&by_token, characters());
        assert_eq!(spelled, (text.clone(), Vec::new()), "{form:?}");
    }
}

/// **A string may hold its own form's markers**: spelled inside an argument, none of them opens a call or ends one.
///
/// **Mutation.** Take a marker's spelling for the vocabulary's token, or end Qwen's and Muse Glimmer's call at the first
/// closing tag: the call falls apart into text.
#[test]
fn a_marker_inside_a_string_is_the_strings() {
    for (form, city) in [
        (
            CallForm::Qwen,
            "a </tool_call> b <tool_call> c </parameter> d",
        ),
        (
            CallForm::Gemma,
            "a <tool_call|> b <|\"|>,x:1} c <|tool_call> d",
        ),
        (CallForm::Mistral, "a [TOOL_CALLS] b [ARGS]{} c"),
        (
            CallForm::MuseGlimmer,
            "a </atem:function_calls> b <|message|> c </atem:parameter> d",
        ),
    ] {
        let pieces = token_pieces(form, &answer(form, city));
        let (content, calls) = read(&schemas(form, true), pieces);
        assert_eq!((content.trim(), calls), ("Let me look.", expected(city)));
    }
    // and by text alone, where the form's own tags say that the value goes on
    for (form, city) in [
        (CallForm::Qwen, "a </tool_call> b"),
        (CallForm::MuseGlimmer, "a </atem:function_calls> b"),
    ] {
        let text = answer(form, city).replace('\u{1}', "");
        assert_eq!(
            read(&schemas(form, false), [text]).1,
            expected(city),
            "{form:?}"
        );
    }
}

/// **What is no whole call of a declared function stays the text it was**, every byte: a call cut anywhere, one of a
/// function nobody declared, and arguments the form does not allow. The next call is read all the same.
#[test]
fn what_is_no_call_stays_the_text_it_was() {
    for form in FORMS {
        let text = answer(form, CITY).replace('\u{1}', "");
        let second = match form {
            CallForm::Qwen | CallForm::Hermes => "\n<tool_call>\n<function=now>",
            CallForm::Gemma => "<|tool_call>call:now",
            CallForm::Mistral => "[TOOL_CALLS]now",
            CallForm::MuseGlimmer => " to=now<|message|>",
        };
        let first = text.rfind(second.trim_start()).expect("the second call");
        let by_text = schemas(form, false);
        for (at, _) in text.char_indices().take_while(|(at, _)| *at < first) {
            let (content, calls) = read(&by_text, [&text[..at]]);
            // the first call is whole a few bytes before the second begins
            let expected = if calls.is_empty() {
                &text[..at]
            } else {
                "Let me look."
            };
            assert_eq!(content.trim_end(), expected.trim_end(), "{form:?} at {at}");
            assert!(calls.is_empty() || at + 12 > first, "{form:?} at {at}");
        }
    }
    for (form, broken) in [
        (
            CallForm::Qwen,
            "<tool_call>\n<function=launch>\n</function>\n</tool_call>",
        ),
        (
            CallForm::Qwen,
            "<tool_call>\n<function=now>\n<parameter=x>\n1\n</parameter>\n</tool_call>",
        ),
        (
            CallForm::Qwen,
            "<tool_call>{\"name\":\"now\",\"arguments\":[1]}</tool_call>",
        ),
        (CallForm::Gemma, "<|tool_call>call:launch{}<tool_call|>"),
        (
            CallForm::Gemma,
            "<|tool_call>call:get_weather{city:Poznań}<tool_call|>",
        ),
        (CallForm::Gemma, "<|tool_call>call:now{}}<tool_call|>"),
        (CallForm::Mistral, "[TOOL_CALLS]launch[ARGS]{}"),
        (CallForm::Mistral, "[TOOL_CALLS]now[ARGS]{\"x\":}"),
        (CallForm::Mistral, "[TOOL_CALLS]now[ARGS][1]"),
        (
            CallForm::MuseGlimmer,
            " to=launch<|message|><atem:function_calls>\n<atem:invoke name=\"launch\">\n</atem:invoke>\n\
             </atem:function_calls>",
        ),
        (
            CallForm::MuseGlimmer,
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n\
             </atem:function_calls>",
        ),
        (CallForm::MuseGlimmer, " to=now<|message|>The time, please."),
    ] {
        let call = answer(form, CITY).replace('\u{1}', "");
        let call = &call["Let me look.\n\n".len()..];
        let (content, calls) = read(&schemas(form, false), [broken, " so ", call]);
        assert_eq!(content.trim_end(), format!("{broken} so"), "{form:?}");
        assert_eq!(calls, expected(CITY), "{form:?} behind {broken}");
    }
}

/// **The declared type speaks where the form writes every value as text**, and only there: a string that looks like a
/// number stays one, a number written for an integer is one, and what the schema does not say is read as JSON where it is.
#[test]
fn a_value_written_as_text_takes_its_declared_type() {
    for (key, text, json) in [
        ("city", "12", "\"12\""),
        ("city", " 12 ", "\" 12 \""),
        ("city", "null", "\"null\""),
        ("days", "3", "3"),
        ("days", "three", "\"three\""),
        ("metric", "True", "true"),
        ("metric", "None", "null"),
        (
            "place",
            "{\"lat\": 1.50, \"a b\": [ ]}",
            "{\"lat\":1.50,\"a b\":[]}",
        ),
        ("note", "null", "null"),
        ("note", "7", "\"7\""),
        ("zone", "null", "null"),
        ("zone", "[1]", "\"[1]\""),
        ("kind", "a", "\"a\""),
        ("named", "7", "\"7\""),
        ("free", "7", "7"),
        ("free", "seven", "\"seven\""),
        ("undeclared", "true", "true"),
    ] {
        let qwen = format!(
            "<tool_call>\n<function=get_weather>\n<parameter={key}>\n{text}\n</parameter>\n</function>\n</tool_call>"
        );
        let muse = format!(
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"{key}\">{text}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
        );
        let expected = vec![("get_weather".to_owned(), format!("{{\"{key}\":{json}}}"))];
        for (form, answer) in [(CallForm::Qwen, qwen), (CallForm::MuseGlimmer, muse)] {
            assert_eq!(
                read(&schemas(form, false), [answer]).1,
                expected,
                "{form:?}, {key}={text}"
            );
        }
    }
    // Hermes' JSON in Qwen's block, its arguments an object or a string holding one
    let hermes = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\", \"id\": 9007199254740993}}\n\
         </tool_call><tool_call>{\"name\":\"now\",\"arguments\":\"{\\\"a\\\": 1}\"}</tool_call>";
    let calls = read(&schemas(CallForm::Qwen, false), [hermes]).1;
    assert_eq!(calls[0].1, "{\"city\":\"Oslo\",\"id\":9007199254740993}");
    assert_eq!(calls[1].1, "{\"a\":1}");
    // Gemma's own: nested empties, a quoted key, a negative and an exponent
    let gemma = "<|tool_call>call:get_weather{ place:{a:[],b:{}}, \"x y\":-1.5e3, hours:[[1],[<|\"|><|\"|>]] }<tool_call|>";
    let calls = read(&schemas(CallForm::Gemma, false), [gemma]).1;
    assert_eq!(
        calls[0].1,
        "{\"place\":{\"a\":[],\"b\":{}},\"x y\":-1.5e3,\"hours\":[[1],[\"\"]]}"
    );
}

/// **A stop string that could begin with a marker's end cuts the marker in two**, so such a marker is read by its text.
#[test]
fn a_marker_cut_by_a_stop_string_is_still_one() {
    let format = CallFormat::of(CallForm::Mistral).with_tokens(|_| true);
    let schemas = ToolSchemas::of(&tools(), &format, &["]]".to_owned()]);
    let pieces = ["[TOOL_CALLS", "]now", "[ARGS", "]", "{}"];
    assert_eq!(read(&schemas, pieces).1.len(), 1);
}

/// **The form is the template's, whatever the model is called**, and a template that shows none is named as such.
#[test]
fn the_form_of_a_call_is_read_off_the_template() {
    for (source, form) in [
        (
            include_str!("../testdata/qwen3.5-0.8b.chat_template.jinja"),
            "qwen",
        ),
        (
            include_str!("../testdata/qwen3.8-27b.chat_template.jinja"),
            "qwen",
        ),
        (
            include_str!("../testdata/qwen4-35b-a3b.chat_template.jinja"),
            "qwen",
        ),
        (
            include_str!("../testdata/muse-glimmer-1.5-30b.chat_template.jinja"),
            "muse-glimmer",
        ),
        (
            include_str!("../testdata/bielik-7b.chat_template.jinja"),
            "none",
        ),
        (
            "{% if tools %}T{% endif %}{{ messages[0].content }}<|tool_call>call:x{}<tool_call|>",
            "gemma",
        ),
        (
            "{% if tools %}T{% endif %}{{ messages[0].content }}[TOOL_CALLS]x[ARGS]{}",
            "mistral",
        ),
        // Mistral's other form, a call's identifier between its name and its arguments
        (
            "{% if tools %}T{% endif %}{{ messages[0].content }}[TOOL_CALLS]x[CALL_ID]y[ARGS]{}",
            "text",
        ),
        (
            "{% if tools %}T{% endif %}{{ messages[0].content }}<|python_tag|>",
            "text",
        ),
    ] {
        let template = ModelDeclaredTemplate::from_source(source, "<s>", "</s>", bundle())
            .expect("the template renders");
        assert_eq!(template.tool_calls(), form);
    }
}

/// What a stream said: its thinking, its reply, the position of each call it gave and why it ended.
#[derive(Default)]
struct Said {
    thinking: String,
    reply: String,
    calls: Vec<String>,
    ended: String,
}

/// Serves `body` in `world` as a stream, and holds what the connection closes one with to what the transport wrote.
fn streamed(
    world: &mut World,
    template: &ModelDeclaredTemplate,
    encoder: &dyn PromptEncoder,
    body: &str,
) -> (ServingOutcome, Said) {
    let request = carried(body).expect("a request that declares its functions");
    let (mut sink, mut started) = (Vec::new(), false);
    let mut stream = EventStreamTransport::chat_completions(&mut sink, &mut started, "m", 1);
    let ports = InstalledPorts {
        verifier: Some(&world.verifier),
        template: Some(template),
        encoder: Some(encoder),
        catalog: Some(&world.catalog),
    };
    let served = world.entry.serve(
        &request,
        &ports,
        &mut world.runtime,
        &mut world.encoder,
        &mut world.results,
        None,
        &clock(),
        &mut world.audit,
        &mut stream,
    );
    let served = served.expect("the run is served");
    stream.finish(&served).expect("the stream closes");
    let sent = String::from_utf8(sink).expect("UTF-8");
    let mut closing = Vec::new();
    let dialect = WireDialect::ChatCompletions;
    finish_seated(&mut closing, &served, dialect, "m", 1, false)
        .expect("the connection closes the stream");
    let closing = String::from_utf8(closing).expect("UTF-8");
    assert!(sent.ends_with(&closing), "{body}: {closing}");
    let mut said = Said::default();
    let frames = sent.lines().filter_map(|line| line.strip_prefix("data: "));
    for frame in frames.filter(|frame| *frame != "[DONE]") {
        let frame = parse_json(frame, &GrammarLimits::strict()).expect("a frame");
        let choices = frame.get("choices").and_then(JsonValue::as_array);
        let choice = &choices.expect("choices")[0];
        let delta = choice.get("delta").expect("a delta");
        let text = |name| delta.get(name).and_then(JsonValue::as_str).unwrap_or("");
        said.thinking.push_str(text("reasoning_content"));
        said.reply.push_str(text("content"));
        let calls = delta.get("tool_calls").and_then(JsonValue::as_array);
        for call in calls.unwrap_or(&[]) {
            assert!(
                said.ended.is_empty(),
                "{body}: a call behind the closing frame"
            );
            let index = call.get("index").expect("an index");
            said.calls.push(index.to_compact_json());
        }
        if let Some(reason) = choice.get("finish_reason").and_then(JsonValue::as_str) {
            said.ended.push_str(reason);
        }
    }
    (served, said)
}

/// **A call an answer ends with is a call, though its thought was never closed**, where the answer came to its end: cut by its
/// budget, thought on or answered behind it, the call is thinking to the letter. The stream says what the whole body says: a
/// call only the end gave goes out before the closing frame, the same bytes whether the transport or the connection closes.
#[test]
fn a_call_that_ends_an_open_thought_is_given_where_the_answer_ended() {
    const CALL: &str = "<tool_call>\n<function=now>\n</function>\n</tool_call>";
    let source = "{{ messages[0].content }}{% if tools %}<tool_call><function=>{% endif %}<think>";
    let template = ModelDeclaredTemplate::from_source(source, "<s>", "</s>", bundle())
        .expect("the template renders");
    let span = || ReasoningSpan::parse("<think>,</think>").expect("a span");
    let words = [
        "Hm.",
        "<tool_call>",
        "\n<function=now>\n</function>\n",
        "</tool_call>",
        "\n",
        "</think>",
        "Done.",
        "<eos>",
    ];
    let thought = format!("Hm.{CALL}");
    for (script, budget, reasoning, content, calls, reason) in [
        (vec![0, 1, 2, 3, 7], 32, "Hm.", "", 1, "tool_calls"),
        (vec![0, 1, 2, 3, 4, 7], 32, "Hm.", "", 1, "tool_calls"),
        (
            vec![0, 1, 2, 3, 4, 1, 2, 3, 7],
            32,
            "Hm.",
            "",
            2,
            "tool_calls",
        ),
        (vec![0, 1, 2, 3, 7], 4, thought.as_str(), "", 0, "length"),
        (
            vec![0, 1, 2, 3, 0, 7],
            32,
            format!("{thought}Hm.").as_str(),
            "",
            0,
            "stop",
        ),
        (
            vec![0, 1, 2, 3, 1, 7],
            32,
            format!("{thought}<tool_call>").as_str(),
            "",
            0,
            "stop",
        ),
        (
            vec![0, 1, 2, 3, 5, 6, 7],
            32,
            thought.as_str(),
            "Done.",
            0,
            "stop",
        ),
    ] {
        let case = format!("{script:?}, at most {budget}");
        let mut world = World::new().declaring_reasoning(span());
        world.runtime = FixtureRuntime::spelling(&words, script);
        let body = format!(
            r#"{{"model":"{MODEL}","max_tokens":{budget},"messages":[{{"role":"user","content":"x"}}],
            "tools":[{{"type":"function","function":{{"name":"now"}}}}]}}"#
        );
        let (served, said) = streamed(&mut world, &template, &FixtureEncoder::over(11), &body);
        let ServingOutcome::Generated(answer) = &served else {
            panic!("a generation request");
        };
        let divided = (answer.reasoning(), answer.text(), answer.tool_calls().len());
        assert_eq!(divided, (reasoning, content, calls), "{case}");
        assert_eq!(
            (said.thinking.as_str(), said.reply.as_str()),
            (reasoning, content),
            "{case}"
        );
        let expected: Vec<String> = (0..calls).map(|at| at.to_string()).collect();
        assert_eq!(
            (said.calls, said.ended.as_str()),
            (expected, reason),
            "{case}"
        );
    }
}

/// The fixture's encoder, a byte a token, whose vocabulary also holds `words`; it keeps the prompts it encoded.
struct Spelled {
    words: &'static [&'static str],
    prompts: std::cell::RefCell<Vec<PromptText>>,
}

impl PromptEncoder for Spelled {
    fn encode(&self, prompt: &PromptText) -> ServingResult<Vec<u32>> {
        self.prompts.borrow_mut().push(prompt.clone());
        FixtureEncoder::over(11).encode(prompt)
    }

    fn tokenizer_version(&self) -> tenta_core_types::ContentHash {
        FixtureEncoder::over(11).tokenizer_version()
    }

    fn token_id_of(&self, spelling: &str) -> Option<u32> {
        let at = self.words.iter().position(|word| *word == spelling)?;
        u32::try_from(at).ok()
    }
}

/// One family's template and what its model writes behind the beginning of a call of `now`.
struct Family {
    form: &'static str,
    source: &'static str,
    span: &'static str,
    /// What the prompt ends in where `now` is demanded, from the thought the template opened on.
    named: &'static str,
    /// The same under `required` with two functions; none where the form cannot begin such a call.
    any: Option<&'static str>,
    /// The vocabulary, its last word the end of sequence.
    words: &'static [&'static str],
    /// The rest of the call, and a second one behind it.
    script: &'static [u32],
    /// The words that name the function where the prompt did not.
    naming: &'static [u32],
}

const FAMILIES: [Family; 5] = [
    Family {
        form: "qwen",
        source: "{{ messages[0].content }}{% if tools %}<tool_call><function=>{% endif %}{{ '<think>\n' }}",
        span: "<think>,</think>",
        named: "<think>\n\n</think>\n\n<tool_call>\n<function=now>\n",
        any: Some("<think>\n\n</think>\n\n<tool_call>"),
        words: &[
            "</function>\n",
            "</tool_call>",
            "<tool_call>",
            "\n<function=now>\n",
            "<eos>",
        ],
        script: &[0, 1, 2, 3, 0, 1, 4],
        naming: &[3],
    },
    Family {
        form: "hermes",
        source: "{{ messages[0].content }}{% if tools %}<tool_call>{\"name\", \"arguments\"}{% endif %}<think>",
        span: "<think>,</think>",
        named: "<think></think><tool_call>\n{\"name\": \"now\", \"arguments\":",
        any: Some("<think></think><tool_call>"),
        words: &[
            " {}}\n",
            "</tool_call>",
            "<tool_call>",
            "\n{\"name\": \"now\", \"arguments\":",
            "<eos>",
        ],
        script: &[0, 1, 2, 3, 0, 1, 4],
        naming: &[3],
    },
    Family {
        form: "gemma",
        source: "{{ messages[0].content }}{% if tools %}<|tool_call>call:{% endif %}{{ '<|channel>thought\n' }}",
        span: "gemma",
        named: "<|channel>thought\n<channel|><|tool_call>call:now{",
        any: Some("<|channel>thought\n<channel|><|tool_call>"),
        words: &["}", "<tool_call|>", "<|tool_call>", "call:now{", "<eos>"],
        script: &[0, 1, 2, 3, 0, 1, 4],
        naming: &[3],
    },
    Family {
        form: "mistral",
        source: "{{ messages[0].content }}{% if tools %}[TOOL_CALLS][ARGS]{% endif %}|",
        span: "[THINK],[/THINK]",
        named: "|[THINK][/THINK][TOOL_CALLS]now[ARGS]",
        any: Some("|[THINK][/THINK][TOOL_CALLS]"),
        // the model goes on to think about its calls, where the answer ends
        words: &[
            "{",
            "}",
            "[TOOL_CALLS]",
            "now",
            "[ARGS]",
            "[THINK]",
            "<eos>",
        ],
        script: &[0, 1, 2, 3, 4, 0, 1, 5, 3, 6],
        naming: &[3, 4],
    },
    Family {
        form: "muse-glimmer",
        source: "{{ messages[0].content }}{% if tools %}<atem:function_calls><|message|>{% endif %}<|start|>assistant",
        span: "muse-glimmer",
        named: "<|start|>assistant to=now<|message|><atem:function_calls>\n<atem:invoke name=\"now\">\n",
        any: None,
        words: &[
            "</atem:invoke>\n</atem:function_calls>",
            "<|eom|>",
            "<|start|>",
            "assistant",
            " to=now",
            "<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"now\">\n",
            "<eos>",
        ],
        script: &[0, 1, 2, 3, 4, 5, 6, 0, 7],
        naming: &[],
    },
];

/// **A call a request demands is made as one the model began itself**, in every family's form: the prompt ends in the
/// call's beginning, a thought the template opened ended before it, and counts as prompt; what the model writes behind it
/// is read as the rest of that call, one behind another, in the stream and in the whole body, without thinking. Under
/// `parallel_tool_calls: false` the answer ends behind the first one. A model that opens its thoughts itself finds an empty
/// one before the call, and its answer ends where it begins another. The function's name stays the client's text.
///
/// **Mutation.** The thought's marker no stop: Mistral's answer has a reply. The splitter not handed the beginning ([`AnswerSplitter::behind`]): every answer is text. The thought left
/// open: the call is thinking.
#[test]
fn a_demanded_call_is_made_in_every_form() {
    const NOW: &str = r#"{"type":"function","function":{"name":"now"}}"#;
    const SAY: &str = r#"{"type":"function","function":{"name":"say"}}"#;
    let named = r#"{"type":"function","function":{"name":"now"}}"#;
    let required = r#""required""#;
    for family in &FAMILIES {
        let template = ModelDeclaredTemplate::from_source(family.source, "<s>", "</s>", bundle())
            .expect("the template renders");
        assert_eq!(template.tool_calls(), family.form);
        let naming: Vec<u32> = [family.naming, family.script].concat();
        let both = format!("{NOW},{SAY}");
        let mut cases = vec![
            (named, both.as_str(), family.named, family.script.to_vec()),
            // the only function there is is the one required
            (required, NOW, family.named, family.script.to_vec()),
        ];
        cases.extend(family.any.map(|any| (required, both.as_str(), any, naming)));
        for (choice, tools, end, script) in cases {
            for (alone, calls) in [(false, 2), (true, 1)] {
                let case = format!("{}, {choice}, alone {alone}", family.form);
                let body = format!(
                    r#"{{"model":"{MODEL}","max_tokens":32,"messages":[{{"role":"user","content":"x"}}],
                    "tools":[{tools}],"tool_choice":{choice},"parallel_tool_calls":{}}}"#,
                    !alone
                );
                let span = ReasoningSpan::parse(family.span).expect("a span");
                let mut world = World::new().declaring_reasoning(span);
                world.runtime = FixtureRuntime::spelling(family.words, script.clone());
                let encoder = Spelled {
                    words: family.words,
                    prompts: std::cell::RefCell::default(),
                };
                let (served, said) = streamed(&mut world, &template, &encoder, &body);
                let ServingOutcome::Generated(answer) = &served else {
                    panic!("a generation request");
                };
                let made: Vec<(&str, &str)> = answer
                    .tool_calls()
                    .iter()
                    .map(|call| (call.name.as_str(), call.arguments.as_str()))
                    .collect();
                assert_eq!(made, vec![("now", "{}"); calls], "{case}");
                assert_eq!((answer.reasoning(), answer.text()), ("", ""), "{case}");
                assert_eq!((said.thinking, said.reply), Default::default(), "{case}");
                assert_eq!(
                    (said.calls.len(), said.ended.as_str()),
                    (calls, "tool_calls")
                );

                let prompts = encoder.prompts.borrow();
                let prompt = prompts.first().expect("a prompt");
                let text = prompt.as_str();
                assert!(text.ends_with(end), "{case}: {text}");
                assert_eq!(answer.prompt_tokens(), text.len(), "{case}");
                let names = prompt
                    .content_ranges()
                    .iter()
                    .map(|range| &text[range.clone()]);
                let by_name = end.matches("now").count();
                assert_eq!(
                    names.filter(|name| *name == "now").count(),
                    by_name,
                    "{case}"
                );
            }
        }
    }
}

/// **An answer asked for without thinking begins behind an empty thought where the template has no word and no switch for
/// it**, the template at the least it knows; a thought the model begins all the same is told apart from its answer, a
/// demanded call finds one empty thought before it, and any other word leaves the thought to the model.
///
/// **Mutation.** The thought not closed: the prompt ends at the bar. Closed for every word: `medium` finds one.
#[test]
fn no_thinking_is_an_empty_thought_where_a_template_has_nothing_to_say_so_by() {
    const SOURCE: &str = "{% set effort = reasoning_effort | default('high', true) %}\
        {% if effort not in ['low', 'high', 'max'] %}{{ raise_exception('low, high or max') }}{% endif %}\
        {{ messages[0].content }}{% if tools %}[TOOL_CALLS][ARGS]{% endif %} {{ effort }}|";
    const WORDS: &[&str] = &["yes", "[THINK]", "hm", "[/THINK]", "{}", "<eos>"];
    let template =
        ModelDeclaredTemplate::from_source(SOURCE, "<s>", "</s>", bundle()).expect("it renders");
    let tool =
        r#","tools":[{"type":"function","function":{"name":"now"}}],"tool_choice":"required""#;
    for (word, more, script, ends, reasoning, text) in [
        ("none", "", vec![0, 5], "x low|[THINK][/THINK]", "", "yes"),
        (
            "none",
            "",
            vec![1, 2, 3, 0, 5],
            "x low|[THINK][/THINK]",
            "hm",
            "yes",
        ),
        ("medium", "", vec![1, 2, 3, 0, 5], "x high|", "hm", "yes"),
        (
            "none",
            tool,
            vec![4, 5],
            "low|[THINK][/THINK][TOOL_CALLS]now[ARGS]",
            "",
            "",
        ),
    ] {
        let body = format!(
            r#"{{"model":"{MODEL}","max_tokens":32,"messages":[{{"role":"user","content":"x"}}],
            "reasoning_effort":"{word}"{more}}}"#
        );
        let span = ReasoningSpan::parse("[THINK],[/THINK]").expect("a span");
        let mut world = World::new().declaring_reasoning(span);
        world.runtime = FixtureRuntime::spelling(WORDS, script);
        let encoder = Spelled {
            words: WORDS,
            prompts: std::cell::RefCell::default(),
        };
        let (served, said) = streamed(&mut world, &template, &encoder, &body);
        let ServingOutcome::Generated(answer) = &served else {
            panic!("a generation request");
        };
        let prompts = encoder.prompts.borrow();
        let prompt = prompts.first().expect("a prompt").as_str();
        assert!(prompt.ends_with(ends), "{word}{more}: {prompt}");
        assert_eq!(
            (answer.reasoning(), answer.text()),
            (reasoning, text),
            "{word}{more}"
        );
        assert_eq!(
            (said.thinking.as_str(), said.reply.as_str()),
            (reasoning, text)
        );
        assert_eq!(answer.tool_calls().len(), usize::from(!more.is_empty()));
    }
}

/// **Muse Glimmer's reply is begun by the server where no thinking is asked for**: its model addresses every message, its
/// thoughts too, and addressed a thought first in 120 of 120 answers that only named the least effort. Beside a declared
/// function the model addresses its message itself, since it may call the function there.
///
/// **Mutation.** The header left out of the prompt: it ends at the assistant. Not handed to the reader: nothing changes in
/// the text here, but a reply that begins with a header of its own would lose it.
#[test]
fn no_thinking_begins_muse_glimmers_reply_to_the_user() {
    const WORDS: &[&str] = &[
        "Oslo",
        "<|message|>",
        " to=self<|message|>hm<|eom|><|start|>assistant to=user<|message|>",
        "<eos>",
    ];
    let source = include_str!("../testdata/muse-glimmer-1.5-30b.chat_template.jinja");
    let template =
        ModelDeclaredTemplate::from_source(source, "<s>", "<|eot|>", bundle()).expect("it renders");
    let tool = r#","tools":[{"type":"function","function":{"name":"now"}}]"#;
    let begun = "<|start|>assistant to=user<|message|>";
    for (word, more, script, ends, reasoning, text) in [
        ("none", "", vec![0, 3], begun, "", "Oslo"),
        ("none", "", vec![1, 0, 3], begun, "", "<|message|>Oslo"),
        (
            "none",
            tool,
            vec![2, 0, 3],
            "<|start|>assistant",
            "hm",
            "Oslo",
        ),
        ("low", "", vec![2, 0, 3], "<|start|>assistant", "hm", "Oslo"),
    ] {
        let body = format!(
            r#"{{"model":"{MODEL}","max_tokens":32,"messages":[{{"role":"user","content":"x"}}],
            "reasoning_effort":"{word}"{more}}}"#
        );
        let mut world = World::new().declaring_reasoning(ReasoningSpan::muse_glimmer());
        world.runtime = FixtureRuntime::spelling(WORDS, script);
        let encoder = Spelled {
            words: WORDS,
            prompts: std::cell::RefCell::default(),
        };
        let (served, said) = streamed(&mut world, &template, &encoder, &body);
        let ServingOutcome::Generated(answer) = &served else {
            panic!("a generation request");
        };
        let prompts = encoder.prompts.borrow();
        let prompt = prompts.first().expect("a prompt").as_str();
        assert!(prompt.ends_with(ends), "{word}{more}: {prompt}");
        assert_eq!(
            (answer.reasoning(), answer.text()),
            (reasoning, text),
            "{word}{more}"
        );
        assert_eq!(
            (said.thinking.as_str(), said.reply.as_str()),
            (reasoning, text)
        );
        assert!(prompt.contains("Reasoning strength: 8."), "{prompt}");
    }
}

/// **A demanded call that is no whole call stays the text it is**, its beginning included: cut by its budget, and calling
/// a function nobody declared.
#[test]
fn a_demanded_call_cut_short_or_undeclared_is_text() {
    let family = &FAMILIES[0];
    let template = ModelDeclaredTemplate::from_source(family.source, "<s>", "</s>", bundle())
        .expect("the template renders");
    let words = &[
        "\n<function=launch>\n</function>\n",
        "</tool_call>",
        "<eos>",
    ];
    let written = format!("<tool_call>{}", words[0]);
    for (budget, ended, text) in [
        (1, "length", written.clone()),
        (32, "stop", format!("{written}</tool_call>")),
    ] {
        let body = format!(
            r#"{{"model":"{MODEL}","max_tokens":{budget},"messages":[{{"role":"user","content":"x"}}],
            "tools":[{{"type":"function","function":{{"name":"now"}}}},{{"type":"function","function":{{"name":"say"}}}}],
            "tool_choice":"required"}}"#
        );
        let span = ReasoningSpan::parse(family.span).expect("a span");
        let mut world = World::new().declaring_reasoning(span);
        world.runtime = FixtureRuntime::spelling(words, vec![0, 1, 2]);
        let (served, said) = streamed(&mut world, &template, &FixtureEncoder::over(11), &body);
        let ServingOutcome::Generated(answer) = &served else {
            panic!("a generation request");
        };
        assert_eq!(
            (answer.text(), answer.tool_calls()),
            (text.as_str(), &[][..])
        );
        assert_eq!((said.reply, said.ended.as_str()), (text, ended));
    }
}

/// **No published prefix ends inside a demanded call's beginning**: a prompt whose last chunk point lies there publishes
/// the point before it, where the same prompt without a demand publishes that one.
///
/// **Mutation.** `shared_tokens` the whole prompt's: the demanded call's prompt publishes 256.
#[test]
fn a_demanded_calls_beginning_is_in_no_published_prefix() {
    let opening = "[TOOL_CALLS]now[ARGS]".len();
    for (forced, published) in [(false, 256), (true, 128)] {
        let beside = if forced { opening } else { 0 };
        // the fixture writes `user:` before a turn and a newline behind it, a byte a token, and cuts chunks of 128
        let content = "a".repeat(262 - "user:\n".len() - beside);
        let turns = vec![crate::ports::PromptTurn::of("user", &content)];
        let request = crate::request::ServingRequest::generation(credential(), MODEL, turns)
            .with_forced_call(forced.then(|| ForcedCall {
                function: Some("now".to_owned()),
                alone: false,
            }));
        let mut world = ConcurrentWorld::over(ScriptedSteps::new(vec![0; 64]).sharing_blocks())
            .expect("a one-seat world");
        let answer = run_one(&mut world, &request).expect("answered");
        assert_eq!(answer.prompt_tokens(), 262);
        let points: Vec<usize> = share_words(&world, "publish")
            .iter()
            .map(|(_, _, at)| *at)
            .collect();
        assert_eq!(points, [published], "forced {forced}");
    }
}

/// **Sixteen finished answers in each family's form are read as llama.cpp's own parsers read them** (`8f3abefc7`), or
/// otherwise on purpose: `testdata/tool-parse-v1.json` holds each text, llama.cpp's reasoning, reply and calls, and where
/// this server means to differ its own answer, written by hand, with the reason. `\u{1}` stands before each marker the model
/// writes as a token.
///
/// llama.cpp lets a call end a thought that goes on behind it (its Muse Glimmer parser keeps even one the answer ends with),
/// drops the words behind a call and those of a call it does not take, hands on half a call, and reads no Gemma call with a
/// `null` or a flag for `exact`.
#[test]
fn finished_answers_are_read_as_llama_cpp_reads_them() {
    let limits = GrammarLimits::strict();
    let read = |text: &str| parse_json(text, &limits).unwrap_or_else(|_| panic!("{text}"));
    let recorded = read(include_str!("../testdata/tool-parse-v1.json"));
    let member =
        |of: &JsonValue, name: &str| of.get(name).unwrap_or_else(|| panic!("{name}")).clone();
    let text = |of: &JsonValue, name: &str| member(of, name).as_str().expect(name).to_owned();
    let body = format!(
        r#"{{"model":"{MODEL}","messages":[{{"role":"user","content":"x"}}],"tools":{}}}"#,
        member(&recorded, "tools").to_compact_json()
    );
    let request = carried(&body).expect("the recorded functions");
    let (mut compared, mut on_purpose) = (0, 0);
    for (family, form, span) in [
        ("qwen3.8-27b", CallForm::Qwen, "<think>,</think>"),
        ("gemma-4-31b", CallForm::Gemma, "gemma"),
        ("nemochonk-nano", CallForm::Mistral, "[THINK],[/THINK]"),
        (
            "muse-glimmer-1.5-30b",
            CallForm::MuseGlimmer,
            "muse-glimmer",
        ),
    ] {
        let format = CallFormat::of(form).with_tokens(|_| true);
        let schemas = ToolSchemas::of(request.tools(), &format, &[]);
        let span = ReasoningSpan::parse(span).expect("a span");
        let answers = member(&member(&recorded, "answers"), family);
        for answer in answers.as_array().expect("answers") {
            // Qwen3.8's prompt opens the thinking
            let opened = form == CallForm::Qwen;
            let mut splitter = AnswerSplitter::new(span.splitter(opened), schemas.reader());
            let mut divided = SplitAnswer::default();
            for piece in token_pieces(form, &text(answer, "text")) {
                divided.join(splitter.push(&piece));
            }
            divided.join(splitter.finish(true));
            let own = answer.get("own");
            let expected = own.unwrap_or(answer);
            let case = format!("{family}, {}", text(answer, "case"));
            let trimmed = |name| text(expected, name).trim().to_owned();
            assert_eq!(divided.reasoning().trim(), trimmed("reasoning"), "{case}");
            assert_eq!(divided.content().trim(), trimmed("content"), "{case}");
            let calls: Vec<JsonValue> = divided
                .calls()
                .iter()
                .map(|call| {
                    JsonValue::Array(vec![
                        JsonValue::String(call.name.clone()),
                        read(&call.arguments),
                    ])
                })
                .collect();
            let expected: Vec<JsonValue> = member(expected, "calls")
                .as_array()
                .expect("calls")
                .iter()
                .map(|call| {
                    let call = call.as_array().expect("a call");
                    JsonValue::Array(vec![
                        call[0].clone(),
                        read(call[1].as_str().expect("arguments")),
                    ])
                })
                .collect();
            assert_eq!(calls, expected, "{case}");
            compared += 1;
            on_purpose += usize::from(own.is_some());
        }
    }
    assert_eq!((compared, on_purpose), (64, 23));
}
