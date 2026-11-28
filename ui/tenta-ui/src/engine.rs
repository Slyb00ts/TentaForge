// =============================================================================
// File: engine.rs
// Description: The only way this crate reaches TentaForge: HTTP, with the chat stream as SSE.
// Example: client.chat_stream(&body, |frame| ControlFlow::Continue(()))?;
// =============================================================================

//! The engine is never linked and never modified for the UI's sake. The UI speaks the same
//! `/v1/chat/completions` an external client speaks, asking for `text/event-stream`. Closing the
//! socket is how a request is cancelled: the UI drops the connection when the browser stops.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::ops::ControlFlow;
use std::time::Duration;

use serde_json::Value;

#[derive(Debug)]
pub enum EngineError {
    /// The engine could not be reached.
    Connect(String),
    /// The engine answered with a status other than 200; the body is its refusal.
    Status(u16, String),
    /// The stream broke or carried `event: error` after the head had gone out.
    Stream(String),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineError::Connect(m) => write!(f, "engine unreachable: {m}"),
            EngineError::Status(code, body) => write!(f, "engine answered {code}: {body}"),
            EngineError::Stream(m) => write!(f, "engine stream failed: {m}"),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum StreamEnd {
    /// `[DONE]` or a clean end of stream.
    Done,
    /// The callback asked to stop; the connection was dropped.
    Cancelled,
}

#[derive(Clone)]
pub struct EngineClient {
    pub address: String,
    pub api_key: Option<String>,
}

/// What one chat chunk carries, in the shape the UI needs.
#[derive(Debug, Default, PartialEq)]
pub struct Delta {
    pub content: String,
    pub reasoning: String,
    /// Tool calls this chunk completes: `(id, name, arguments)`; the engine sends each whole in one frame.
    pub tool_calls: Vec<(String, String, String)>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    /// The engine's request number, `<n>` of the chunk's `chatcmpl-<n>`: the id its `/v1/stats` lists.
    pub request: Option<String>,
}

pub fn parse_delta(chunk: &Value) -> Delta {
    let delta = &chunk["choices"][0]["delta"];
    let text = |value: &Value| value.as_str().unwrap_or_default().to_owned();
    let usage = &chunk["usage"];
    // A tool call arrives whole in one frame. The chat has no tool-result loop, so the call is shown as
    // a block in the answer instead of leaving a turn that looks empty.
    let mut content = text(&delta["content"]);
    let mut tool_calls = Vec::new();
    for call in delta["tool_calls"].as_array().into_iter().flatten() {
        let function = &call["function"];
        let name = function["name"].as_str().unwrap_or("?");
        let arguments = function["arguments"].as_str().unwrap_or("{}");
        content.push_str(&format!("\n```json\n// tool call: {name}\n{arguments}\n```\n"));
        tool_calls.push((call["id"].as_str().unwrap_or("call").to_owned(), name.to_owned(), arguments.to_owned()));
    }
    Delta {
        tool_calls,
        content,
        reasoning: text(&delta["reasoning_content"]),
        prompt_tokens: usage["prompt_tokens"].as_u64(),
        completion_tokens: usage["completion_tokens"].as_u64(),
        cached_tokens: usage["prompt_tokens_details"]["cached_tokens"].as_u64(),
        request: chunk["id"].as_str().map(|id| id.strip_prefix("chatcmpl-").unwrap_or(id).to_owned()).filter(|id| !id.is_empty()),
    }
}

impl EngineClient {
    pub fn new(address: impl Into<String>, api_key: Option<String>) -> Self {
        Self { address: address.into(), api_key }
    }

    fn connect(&self) -> Result<TcpStream, EngineError> {
        let target = self
            .address
            .to_socket_addrs()
            .map_err(|e| EngineError::Connect(e.to_string()))?
            .next()
            .ok_or_else(|| EngineError::Connect("no address".into()))?;
        let stream = TcpStream::connect_timeout(&target, Duration::from_secs(3)).map_err(|e| EngineError::Connect(e.to_string()))?;
        stream.set_nodelay(true).ok();
        // A long prefill is silence on the wire; a dead engine is silence too, so the bound is generous but finite.
        stream.set_read_timeout(Some(Duration::from_secs(600))).ok();
        Ok(stream)
    }

    /// Streams one chat completion. `on_chunk` sees each parsed JSON chunk and may stop the run.
    pub fn chat_stream(
        &self,
        body: &Value,
        mut on_chunk: impl FnMut(&Value) -> ControlFlow<()>,
    ) -> Result<StreamEnd, EngineError> {
        let payload = body.to_string();
        let mut stream = self.connect()?;
        let auth = self.api_key.as_deref().map(|key| format!("Authorization: Bearer {key}\r\n")).unwrap_or_default();
        write!(
            stream,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\n{auth}Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            self.address,
            payload.len()
        )
        .map_err(|e| EngineError::Connect(e.to_string()))?;
        let mut reader = BufReader::new(stream);

        let mut status_line = String::new();
        reader.read_line(&mut status_line).map_err(|e| EngineError::Stream(e.to_string()))?;
        let status: u16 = status_line.split(' ').nth(1).and_then(|code| code.parse().ok()).ok_or_else(|| EngineError::Stream(format!("bad status line: {}", status_line.trim())))?;
        let mut content_length = None;
        loop {
            let mut header = String::new();
            let read = reader.read_line(&mut header).map_err(|e| EngineError::Stream(e.to_string()))?;
            if read == 0 || header.trim().is_empty() {
                break;
            }
            if let Some((name, value)) = header.split_once(':')
                && name.eq_ignore_ascii_case("content-length") {
                    content_length = value.trim().parse::<usize>().ok();
                }
        }
        if status != 200 {
            let mut body = String::new();
            let cap = content_length.unwrap_or(64 * 1024).min(64 * 1024) as u64;
            reader.by_ref().take(cap).read_to_string(&mut body).ok();
            return Err(EngineError::Status(status, body));
        }

        let mut event = String::new();
        let mut data = String::new();
        loop {
            let mut line = String::new();
            let read = reader.read_line(&mut line).map_err(|e| EngineError::Stream(e.to_string()))?;
            if read == 0 {
                return Ok(StreamEnd::Done);
            }
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                if data.is_empty() {
                    event.clear();
                    continue;
                }
                let frame = std::mem::take(&mut data);
                let name = std::mem::take(&mut event);
                if name == "error" {
                    return Err(EngineError::Stream(frame));
                }
                if frame == "[DONE]" {
                    return Ok(StreamEnd::Done);
                }
                // Frames that are not chat chunks (`event: fragment`, an empty `{}`) carry nothing the UI shows.
                if let Ok(value) = serde_json::from_str::<Value>(&frame)
                    && on_chunk(&value).is_break() {
                        return Ok(StreamEnd::Cancelled);
                    }
            } else if let Some(rest) = line.strip_prefix("data:") {
                if !data.is_empty() {
                    data.push('\n');
                }
                data.push_str(rest.strip_prefix(' ').unwrap_or(rest));
            } else if let Some(rest) = line.strip_prefix("event:") {
                event = rest.trim().to_owned();
            }
        }
    }

    /// A cheap reachability probe for the status pill: any HTTP answer means the engine is up.
    /// `GET /v1/stats`: the engine's live seats, KV pool and in-flight requests. An engine built
    /// before the route existed answers 404, which the caller treats as "not supported".
    pub fn stats(&self) -> Result<Value, EngineError> {
        let mut stream = self.connect()?;
        stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
        let auth = self.api_key.as_ref().map(|k| format!("Authorization: Bearer {k}\r\n")).unwrap_or_default();
        let request = format!("GET /v1/stats HTTP/1.1\r\nHost: {}\r\n{auth}Accept: application/json\r\nConnection: close\r\n\r\n", self.address);
        stream.write_all(request.as_bytes()).map_err(|e| EngineError::Connect(e.to_string()))?;
        let mut raw = Vec::new();
        stream.take(1 << 20).read_to_end(&mut raw).map_err(|e| EngineError::Stream(e.to_string()))?;
        let text = String::from_utf8_lossy(&raw);
        let (head, body) = text.split_once("\r\n\r\n").ok_or_else(|| EngineError::Stream("no response head".into()))?;
        let status: u16 = head.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
        if status != 200 {
            return Err(EngineError::Status(status, body.to_owned()));
        }
        // A chunked body would put sizes around the JSON; the object is the span between the outer braces.
        let (start, end) = (body.find('{'), body.rfind('}'));
        match (start, end) {
            (Some(s), Some(e)) if s < e => serde_json::from_str(&body[s..=e]).map_err(|e| EngineError::Stream(e.to_string())),
            _ => Err(EngineError::Stream("no JSON object".into())),
        }
    }

    pub fn is_up(&self) -> bool {
        let Ok(mut stream) = self.connect() else { return false };
        stream.set_read_timeout(Some(Duration::from_secs(2))).ok();
        if write!(stream, "GET /v1/models HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n", self.address).is_err() {
            return false;
        }
        let mut head = [0u8; 8];
        stream.read(&mut head).is_ok_and(|read| read >= 5 && head.starts_with(b"HTTP/"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_shot_server(response: &'static str) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut head = Vec::new();
            let mut chunk = [0u8; 256];
            while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = stream.read(&mut chunk).unwrap();
                head.extend_from_slice(&chunk[..n]);
            }
            assert!(String::from_utf8_lossy(&head).starts_with("GET /v1/stats HTTP/1.1"));
            stream.write_all(response.as_bytes()).unwrap();
        });
        address
    }

    #[test]
    fn stats_are_read_from_the_engine_with_the_credential_and_a_404_is_reported_as_such() {
        let ok = one_shot_server("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 27\r\n\r\n{\"uptime_ms\":5,\"models\":[]}  ");
        let v = EngineClient::new(ok, Some("k".into())).stats().unwrap();
        assert_eq!(v["uptime_ms"], 5);
        let missing = one_shot_server("HTTP/1.1 404 Not Found\r\nContent-Length: 2\r\n\r\n{}");
        assert!(matches!(EngineClient::new(missing, None).stats(), Err(EngineError::Status(404, _))));
    }

    #[test]
    fn reads_content_reasoning_and_usage() {
        let chunk: Value = serde_json::json!({
            "choices": [{"delta": {"content": "Hi", "reasoning_content": "thinking \u{1F4AD} naïve"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 10}}
        });
        let delta = parse_delta(&chunk);
        assert_eq!(delta.content, "Hi");
        assert_eq!(delta.reasoning, "thinking \u{1F4AD} naïve");
        assert_eq!((delta.prompt_tokens, delta.completion_tokens, delta.cached_tokens), (Some(12), Some(3), Some(10)));
    }

    #[test]
    fn the_engines_request_number_is_read_from_the_chunk_id() {
        assert_eq!(parse_delta(&serde_json::json!({ "id": "chatcmpl-417", "choices": [] })).request.as_deref(), Some("417"));
        assert_eq!(parse_delta(&serde_json::json!({ "id": "other-9" })).request.as_deref(), Some("other-9"));
        assert_eq!(parse_delta(&serde_json::json!({ "id": "chatcmpl-" })).request, None);
    }

    #[test]
    fn a_chunk_without_a_delta_is_empty() {
        assert_eq!(parse_delta(&serde_json::json!({})), Delta::default());
    }

    #[test]
    fn a_tool_call_frame_becomes_a_visible_block() {
        let chunk: Value = serde_json::from_str(r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Oslo\"}"}}]}}]}"#).unwrap();
        let delta = parse_delta(&chunk);
        assert!(delta.content.contains("tool call: get_weather") && delta.content.contains("Oslo"), "{}", delta.content);
    }
}
