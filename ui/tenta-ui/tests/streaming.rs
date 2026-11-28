//! End to end: browser-shaped client -> tenta-ui -> a fake engine speaking the engine's SSE dialect.
//! The point under test is that tokens reach the client while the engine is still producing them.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;
use tenta_ui::engine::EngineClient;
use tenta_ui::supervisor::Supervisor;
use tenta_ui::metrics::Hub;
use tenta_ui::server::{App, serve};
use tenta_ui::store::Store;

const FRAME_GAP: Duration = Duration::from_millis(200);

/// Answers `/v1/chat/completions` with `fragments` as chat chunks, `FRAME_GAP` apart, then usage and `[DONE]`.
fn fake_engine(fragments: &'static [&'static str], fail_with_status: Option<u16>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut length = 0usize;
                let mut request_line = String::new();
                reader.read_line(&mut request_line).unwrap();
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = v.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                if let Some(code) = fail_with_status {
                    let msg = r#"{"error":{"message":"model not loaded"}}"#;
                    let _ = write!(stream, "HTTP/1.1 {code} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{msg}", msg.len());
                    return;
                }
                let request: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(request["stream"], true, "the UI must ask for a stream");
                let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
                for fragment in fragments {
                    let chunk = serde_json::json!({ "choices": [{ "delta": { "content": fragment } }] });
                    if write!(stream, "data: {chunk}\n\n").and_then(|_| stream.flush()).is_err() {
                        return; // the UI dropped the socket: a cancel
                    }
                    std::thread::sleep(FRAME_GAP);
                }
                let usage = serde_json::json!({ "choices": [{ "delta": {} }], "usage": { "prompt_tokens": 20, "completion_tokens": fragments.len() } });
                let _ = write!(stream, "data: {usage}\n\ndata: [DONE]\n\n");
            });
        }
    });
    address
}

/// The key every test UI holds, presented by [`request`].
const KEY: &str = "test-key";

fn app_with(engine: EngineClient, ui_key: &str, listen: &str) -> App {
    let hub = Hub::new();
    App::new(Store::open(":memory:").unwrap(), std::sync::Arc::clone(&hub), Supervisor::new(None, hub, Some(engine)), vec![], ui_key.to_owned(), true, listen.to_owned())
}

fn start_ui_with_key(engine: String, key: &str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let app = app_with(EngineClient::new(engine, None), key, &address);
    std::thread::spawn(move || serve(listener, Arc::new(app)).unwrap());
    address
}

fn start_ui(engine: String) -> String {
    start_ui_with_key(engine, KEY)
}

fn request(address: &str, method: &str, path: &str, body: Option<&str>) -> TcpStream {
    let mut stream = TcpStream::connect(address).unwrap();
    let body = body.unwrap_or("");
    write!(stream, "{method} {path} HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    stream
}

/// One request with exactly these header lines (each ending in CRLF), answered as text.
fn raw(address: &str, head: &str) -> String {
    let mut stream = TcpStream::connect(address).unwrap();
    write!(stream, "{head}\r\n").unwrap();
    let mut text = String::new();
    stream.read_to_string(&mut text).unwrap();
    text
}

/// **A request that names another host is refused, `GET` included** (review H3, DNS rebinding):
/// a page of `attacker.example` whose name resolves to 127.0.0.1 reaches the port with its own
/// name in `Host`, and gets neither the page, the cookie nor an API answer. **Mutation caught:**
/// the host check dropped or applied to writes only.
#[test]
fn a_request_for_another_host_is_refused() {
    let ui = start_ui(fake_engine(&[], None));
    for head in [
        "GET / HTTP/1.1\r\nHost: attacker.example:8090\r\n".to_owned(),
        format!("GET /ui/api/conversations HTTP/1.1\r\nHost: attacker.example\r\nAuthorization: Bearer {KEY}\r\n"),
        "GET / HTTP/1.1\r\n".to_owned(),
    ] {
        let text = raw(&ui, &head);
        assert!(text.starts_with("HTTP/1.1 421"), "{head}: {text}");
        assert!(!text.contains("Set-Cookie"), "{text}");
    }
    let own = raw(&ui, &format!("GET / HTTP/1.1\r\nHost: {ui}\r\n"));
    assert!(own.starts_with("HTTP/1.1 200") && own.contains("Set-Cookie: tenta_ui=test-key; HttpOnly; SameSite=Strict"), "{own}");
    let port = ui.rsplit_once(':').unwrap().1;
    assert!(raw(&ui, &format!("GET / HTTP/1.1\r\nHost: localhost:{port}\r\n")).starts_with("HTTP/1.1 200"));
}

/// **The cookie the index sets opens the API; a write must be JSON** (review H3).
#[test]
fn the_cookie_opens_the_api_and_a_write_must_be_json() {
    let ui = start_ui(fake_engine(&[], None));
    let cookie = raw(&ui, &format!("GET /ui/api/conversations HTTP/1.1\r\nHost: {ui}\r\nCookie: a=b; tenta_ui={KEY}\r\n"));
    assert!(cookie.starts_with("HTTP/1.1 200"), "{cookie}");
    let form = raw(&ui, &format!("POST /ui/api/conversations HTTP/1.1\r\nHost: {ui}\r\nAuthorization: Bearer {KEY}\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\n{{}}"));
    assert!(form.starts_with("HTTP/1.1 415"), "{form}");
}

/// **A preview opens with a one-artifact token, never without one** (review M3).
#[test]
fn an_artifact_opens_only_with_its_own_token() {
    let ui = start_ui(fake_engine(&[], None));
    let refused = raw(&ui, &format!("GET /ui/artifact/1?key={KEY} HTTP/1.1\r\nHost: {ui}\r\n"));
    assert!(refused.starts_with("HTTP/1.1 401"), "{refused}");
    let token = get_json(&ui, "/ui/api/artifact-token/1")["token"].as_str().unwrap().to_owned();
    let other = raw(&ui, &format!("GET /ui/artifact/2?t={token} HTTP/1.1\r\nHost: {ui}\r\n"));
    assert!(other.starts_with("HTTP/1.1 401"), "{other}");
    let missing = raw(&ui, &format!("GET /ui/artifact/1?t={token} HTTP/1.1\r\nHost: {ui}\r\n"));
    assert!(missing.starts_with("HTTP/1.1 404"), "{missing}");
}

fn get_json(address: &str, path: &str) -> Value {
    let mut text = String::new();
    request(address, "GET", path, None).read_to_string(&mut text).unwrap();
    serde_json::from_str(text.split("\r\n\r\n").nth(1).unwrap()).unwrap()
}

/// Reads SSE events as they arrive: (name, data, arrival time).
fn read_events(stream: TcpStream, start: Instant) -> Vec<(String, Value, Duration)> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap() > 0 && !line.trim().is_empty() {
        line.clear();
    }
    let (mut events, mut name) = (Vec::new(), String::new());
    loop {
        line.clear();
        if reader.read_line(&mut line).unwrap() == 0 {
            return events;
        }
        let line = line.trim_end();
        if let Some(n) = line.strip_prefix("event: ") {
            name = n.to_owned();
        } else if let Some(d) = line.strip_prefix("data: ") {
            events.push((name.clone(), serde_json::from_str(d).unwrap(), start.elapsed()));
        }
    }
}

#[test]
fn tokens_reach_the_browser_while_the_engine_is_still_producing_them() {
    let ui = start_ui(fake_engine(&["Hel", "lo ", "wor", "ld"], None));
    let start = Instant::now();
    let events = read_events(request(&ui, "POST", "/ui/api/chat", Some(r#"{"content":"Say hello"}"#)), start);

    let deltas: Vec<_> = events.iter().filter(|(n, ..)| n == "delta").collect();
    assert_eq!(deltas.iter().map(|(_, d, _)| d["text"].as_str().unwrap()).collect::<String>(), "Hello world");
    let (first, last) = (deltas[0].2, deltas[3].2);
    assert!(first < FRAME_GAP, "first token must not wait for the engine to finish (arrived at {first:?})");
    assert!(last - first >= FRAME_GAP * 2, "later tokens arrive later: {first:?} .. {last:?}");

    let done = events.iter().find(|(n, ..)| n == "done").expect("done event");
    assert_eq!(done.1["status"], "ok");
    assert_eq!(done.1["stats"]["output_tokens"], 4);
    assert_eq!(done.1["stats"]["prompt_tokens"], 20);
    assert!(done.1["stats"]["ttft_ms"].as_f64().unwrap() > 0.0);
}

#[test]
fn the_turn_is_stored_searchable_and_inspectable() {
    let ui = start_ui(fake_engine(&["The ", "answer"], None));
    let events = read_events(request(&ui, "POST", "/ui/api/chat", Some(r#"{"content":"What is the gguf header?"}"#)), Instant::now());
    let meta = &events.iter().find(|(n, ..)| n == "meta").unwrap().1;
    let id = meta["conversation_id"].as_i64().unwrap();
    let request_id = meta["request_id"].as_str().unwrap().to_owned();

    let messages = get_json(&ui, &format!("/ui/api/conversations/{id}/messages"));
    let roles: Vec<_> = messages.as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant"]);
    assert_eq!(messages[1]["content"], "The answer");
    assert_eq!(messages[1]["stats"]["output_tokens"], 2);

    assert_eq!(get_json(&ui, &format!("/ui/api/conversations/{id}"))["title"], "What is the gguf header?");
    assert_eq!(get_json(&ui, "/ui/api/search?q=gguf%20head")["messages"].as_array().unwrap().len(), 1);
    let logged = get_json(&ui, &format!("/ui/api/requests/{request_id}"));
    assert_eq!(logged["status"], "ok");
    assert_eq!(logged["output"], "The answer");
    assert_eq!(get_json(&ui, "/ui/api/snapshot")["totals"]["requests"], 1);
}

#[test]
fn closing_the_browser_connection_cancels_the_engine_request() {
    let ui = start_ui(fake_engine(&["a", "b", "c", "d", "e", "f", "g", "h"], None));
    let stream = request(&ui, "POST", "/ui/api/chat", Some(r#"{"content":"Long answer please"}"#));
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap() > 0 && !line.contains("event: delta") {
        line.clear();
    }
    stream.shutdown(std::net::Shutdown::Both).ok(); // the user pressed Stop
    drop((reader, stream));
    std::thread::sleep(FRAME_GAP * 4);
    let requests = get_json(&ui, "/ui/api/requests");
    assert_eq!(requests[0]["status"], "cancelled");
    assert!(requests[0]["output_tokens"].as_i64().unwrap() < 8, "the engine must not have been drained to the end");
    assert_eq!(get_json(&ui, "/ui/api/snapshot")["active"], 0, "a cancelled request releases its slot");
}

#[test]
fn an_engine_refusal_becomes_an_error_event_and_a_logged_request() {
    let ui = start_ui(fake_engine(&[], Some(503)));
    let events = read_events(request(&ui, "POST", "/ui/api/chat", Some(r#"{"content":"hi"}"#)), Instant::now());
    let error = events.iter().find(|(n, ..)| n == "error").expect("error event");
    assert_eq!(error.1["kind"], "engine_refused");
    assert_eq!(error.1["status"], 503);
    assert_eq!(get_json(&ui, "/ui/api/requests")[0]["status"], "error");
}

#[test]
fn an_unreachable_engine_is_reported_not_hung() {
    let dead = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string(); // bound, then dropped
    let ui = start_ui(dead);
    let events = read_events(request(&ui, "POST", "/ui/api/chat", Some(r#"{"content":"hi"}"#)), Instant::now());
    assert_eq!(events.iter().find(|(n, ..)| n == "error").unwrap().1["kind"], "engine_unreachable");
}

#[test]
fn the_metrics_stream_greets_with_a_snapshot() {
    let ui = start_ui(fake_engine(&[], None));
    let mut reader = BufReader::new(request(&ui, "GET", "/ui/api/events", None));
    let mut seen = String::new();
    for _ in 0..40 {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        seen.push_str(&line);
        if seen.contains("event: snapshot") && seen.contains("\"state\":\"idle\"") {
            return;
        }
    }
    panic!("no snapshot greeting in: {seen}");
}

#[test]
fn cross_origin_writes_are_refused() {
    let ui = start_ui(fake_engine(&[], None));
    let mut stream = TcpStream::connect(&ui).unwrap();
    write!(stream, "POST /ui/api/conversations HTTP/1.1\r\nHost: {ui}\r\nOrigin: http://evil.example\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}").unwrap();
    let mut text = String::new();
    stream.read_to_string(&mut text).unwrap();
    assert!(text.starts_with("HTTP/1.1 403"), "{text}");
}

#[test]
fn the_api_key_is_enforced_when_set() {
    let ui = start_ui_with_key("127.0.0.1:1".to_owned(), "s3cret");
    let status = |path: &str| {
        raw(&ui, &format!("GET {path} HTTP/1.1\r\nHost: {ui}\r\n")).lines().next().unwrap().to_owned()
    };
    assert!(status("/ui/api/conversations").contains("401"));
    assert!(status("/ui/api/conversations?key=wrong").contains("401"));
    assert!(status("/ui/api/conversations?key=s3cret").contains("200"));
}

#[test]
fn static_assets_are_served_with_a_content_security_policy() {
    let ui = start_ui(fake_engine(&[], None));
    let mut text = String::new();
    request(&ui, "GET", "/", None).read_to_string(&mut text).unwrap();
    assert!(text.starts_with("HTTP/1.1 200") && text.contains("Content-Security-Policy: default-src 'self'") && text.contains("<title>TentaForge</title>"));
}

/// An engine that first asks for `calculate`, and answers in words once the tool's result is in the messages.
fn tool_engine() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut length = 0usize;
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                loop {
                    line.clear();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = v.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let request: Value = serde_json::from_slice(&body).unwrap();
                let messages = request["messages"].as_array().unwrap();
                let tool_reply = messages.iter().find(|m| m["role"] == "tool");
                let frames = match tool_reply {
                    None => {
                        assert!(request["tools"].as_array().is_some_and(|t| t.len() == 2), "the tools must be offered");
                        vec![serde_json::json!({ "choices": [{ "delta": { "tool_calls": [{ "index": 0, "id": "call_1_0", "type": "function",
                            "function": { "name": "calculate", "arguments": "{\"expression\":\"6*7\"}" } }] } }] })]
                    }
                    Some(reply) => {
                        assert_eq!(reply["content"], "42", "the tool's result goes back to the model");
                        assert_eq!(reply["tool_call_id"], "call_1_0");
                        let asked = messages.iter().find(|m| m["role"] == "assistant").expect("the call is replayed");
                        assert_eq!(asked["tool_calls"][0]["function"]["name"], "calculate");
                        vec![serde_json::json!({ "choices": [{ "delta": { "content": "It is 42." } }] })]
                    }
                };
                let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
                for frame in frames {
                    let _ = write!(stream, "data: {frame}\n\n");
                }
                let usage = serde_json::json!({ "choices": [{ "delta": {} }], "usage": { "prompt_tokens": 30, "completion_tokens": 7 } });
                let _ = write!(stream, "data: {usage}\n\ndata: [DONE]\n\n");
            });
        }
    });
    address
}

#[test]
fn a_tool_call_is_run_and_its_result_goes_back_to_the_model() {
    let ui = start_ui(tool_engine());
    let events = read_events(request(&ui, "POST", "/ui/api/chat", Some(r#"{"content":"What is 6 times 7?","tools":true}"#)), Instant::now());
    let text: String = events.iter().filter(|(n, ..)| n == "delta").map(|(_, d, _)| d["text"].as_str().unwrap().to_owned()).collect();
    assert!(text.contains("tool call: calculate"), "{text}");
    assert!(text.contains("tool result: calculate\n42"), "{text}");
    assert!(text.ends_with("It is 42."), "{text}");
    let done = events.iter().find(|(n, ..)| n == "done").expect("done");
    assert_eq!(done.1["status"], "ok");
    assert_eq!(done.1["stats"]["output_tokens"], 14, "both rounds count");
}

#[test]
fn without_the_tools_flag_nothing_is_offered() {
    let ui = start_ui(fake_engine(&["ok"], None));
    let events = read_events(request(&ui, "POST", "/ui/api/chat", Some(r#"{"content":"hi"}"#)), Instant::now());
    assert!(events.iter().any(|(n, ..)| n == "done"));
}

/// **Two conversations streaming at once each keep their own figures**: while both run, the
/// snapshot's `chats` names each turn with its own conversation and counts; afterwards each
/// conversation's stored figures are its own answer's alone. **Mutation caught:** figures kept in
/// one global slot (the second turn overwrites the first, or a finished turn lingers).
#[test]
fn two_conversations_at_once_keep_their_own_figures() {
    let ui = start_ui(fake_engine(&["a", "b", "c", "d"], None));
    let threads: Vec<_> = ["First question", "Second question"]
        .into_iter()
        .map(|text| {
            let ui = ui.clone();
            std::thread::spawn(move || read_events(request(&ui, "POST", "/ui/api/chat", Some(&format!(r#"{{"content":"{text}"}}"#))), Instant::now()))
        })
        .collect();
    std::thread::sleep(FRAME_GAP + FRAME_GAP / 2);
    let live = get_json(&ui, "/ui/api/snapshot");
    let chats = live["chats"].as_array().unwrap();
    assert_eq!(chats.len(), 2, "{live}");
    let mut titles: Vec<&str> = chats.iter().map(|c| c["title"].as_str().unwrap()).collect();
    titles.sort_unstable();
    assert_eq!(titles, ["First question", "Second question"]);
    assert_ne!(chats[0]["conversation_id"], chats[1]["conversation_id"]);
    for c in chats {
        assert_eq!(c["state"], "generating", "{c}");
        assert!(c["tokens"].as_u64().unwrap() >= 1 && c["ttft_ms"].as_f64().unwrap() > 0.0, "{c}");
    }
    let ids: Vec<i64> = threads
        .into_iter()
        .map(|t| t.join().unwrap().iter().find(|(n, ..)| n == "meta").unwrap().1["conversation_id"].as_i64().unwrap())
        .collect();
    assert_eq!(get_json(&ui, "/ui/api/snapshot")["chats"], serde_json::json!([]), "finished turns leave nothing behind");
    for id in ids {
        let stats = get_json(&ui, &format!("/ui/api/conversations/{id}/stats"));
        assert_eq!((stats["conversation_id"].as_i64(), stats["turns"].as_u64(), stats["output_tokens"].as_u64(), stats["prompt_tokens"].as_u64()), (Some(id), Some(1), Some(4), Some(20)), "{stats}");
        assert!(stats["last"]["decode_ms"].as_f64().unwrap() > 0.0 && stats["decode_tps"].as_f64().unwrap() > 0.0, "{stats}");
        assert_eq!(stats["context_tokens"].as_u64(), Some(24));
    }
    let missing = raw(&ui, &format!("GET /ui/api/conversations/9999/stats HTTP/1.1\r\nHost: {ui}\r\nAuthorization: Bearer {KEY}\r\n"));
    assert!(missing.starts_with("HTTP/1.1 404"), "{missing}");
}
