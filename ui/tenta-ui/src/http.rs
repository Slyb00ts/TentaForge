// =============================================================================
// File: http.rs
// Description: A bounded HTTP/1.1 reader and writer over std::net, with server-sent events.
// Example: let request = read_request(&mut BufReader::new(&stream))?;
// =============================================================================

//! The UI process is a thin server, so it carries no web framework. Everything a browser sends is
//! untrusted: the head and the body are bounded before they are read, and a body without
//! `Content-Length` is refused rather than guessed.

use std::io::{self, BufRead, Write};

use serde_json::Value;

/// The request line and all headers together.
pub const MAX_HEAD: usize = 32 * 1024;
/// A request body (a message with attachments is the largest thing a browser sends).
pub const MAX_BODY: usize = 8 * 1024 * 1024;

#[derive(Debug)]
pub enum HttpError {
    Io(io::Error),
    Bad(&'static str),
    TooLarge,
    LengthRequired,
}

impl From<io::Error> for HttpError {
    fn from(error: io::Error) -> Self {
        HttpError::Io(error)
    }
}

#[derive(Debug, Clone)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub query: String,
    /// Header names are lower-cased.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(key, _)| key == name).map(|(_, value)| value.as_str())
    }

    pub fn query_param(&self, name: &str) -> Option<String> {
        self.query.split('&').find_map(|pair| {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            (percent_decode(key) == name).then(|| percent_decode(value))
        })
    }

    pub fn json(&self) -> Result<Value, HttpError> {
        serde_json::from_slice(&self.body).map_err(|_| HttpError::Bad("body is not JSON"))
    }
}

pub fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while let Some(&byte) = bytes.get(at) {
        match byte {
            b'+' => out.push(b' '),
            b'%' => {
                let hex = bytes.get(at + 1..at + 3).and_then(|pair| std::str::from_utf8(pair).ok());
                match hex.and_then(|pair| u8::from_str_radix(pair, 16).ok()) {
                    Some(value) => {
                        out.push(value);
                        at += 2;
                    }
                    None => out.push(b'%'),
                }
            }
            other => out.push(other),
        }
        at += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// One line, bounded by what is left of the head budget before it is allocated.
fn read_line_capped<R: BufRead>(reader: &mut R, budget: &mut usize) -> Result<String, HttpError> {
    let mut line = Vec::new();
    loop {
        let buffer = reader.fill_buf()?;
        if buffer.is_empty() {
            return Err(HttpError::Bad("connection closed inside the head"));
        }
        let (take, found) = match buffer.iter().position(|&byte| byte == b'\n') {
            Some(index) => (index + 1, true),
            None => (buffer.len(), false),
        };
        if take > *budget {
            return Err(HttpError::TooLarge);
        }
        *budget -= take;
        line.extend_from_slice(&buffer[..take]);
        reader.consume(take);
        if found {
            break;
        }
    }
    while matches!(line.last(), Some(b'\n' | b'\r')) {
        line.pop();
    }
    String::from_utf8(line).map_err(|_| HttpError::Bad("head is not UTF-8"))
}

pub fn read_request<R: BufRead>(reader: &mut R) -> Result<Request, HttpError> {
    let mut budget = MAX_HEAD;
    let line = read_line_capped(reader, &mut budget)?;
    let mut parts = line.split(' ');
    let method = parts.next().filter(|m| !m.is_empty()).ok_or(HttpError::Bad("request line"))?;
    let target = parts.next().ok_or(HttpError::Bad("request line"))?;
    if !parts.next().is_some_and(|version| version.starts_with("HTTP/1.")) {
        return Err(HttpError::Bad("not HTTP/1.x"));
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let mut headers = Vec::new();
    loop {
        let header = read_line_capped(reader, &mut budget)?;
        if header.is_empty() {
            break;
        }
        let (name, value) = header.split_once(':').ok_or(HttpError::Bad("header line"))?;
        headers.push((name.trim().to_ascii_lowercase(), value.trim().to_owned()));
    }
    let mut request = Request {
        method: method.to_owned(),
        path: percent_decode(path),
        query: query.to_owned(),
        headers,
        body: Vec::new(),
    };
    if request.header("transfer-encoding").is_some() {
        return Err(HttpError::LengthRequired);
    }
    if let Some(length) = request.header("content-length") {
        let length: usize = length.parse().map_err(|_| HttpError::Bad("content-length"))?;
        if length > MAX_BODY {
            return Err(HttpError::TooLarge);
        }
        let mut body = vec![0u8; length];
        reader.read_exact(&mut body)?;
        request.body = body;
    }
    Ok(request)
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        421 => "Misdirected Request",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

const SECURITY: &str = "X-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nCross-Origin-Resource-Policy: same-origin\r\nContent-Security-Policy: default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'\r\n";

pub fn respond<W: Write>(w: &mut W, status: u16, content_type: &str, body: &[u8], cache: &str) -> io::Result<()> {
    write!(
        w,
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: {cache}\r\n{SECURITY}Connection: close\r\n\r\n",
        reason(status),
        body.len()
    )?;
    w.write_all(body)?;
    w.flush()
}

/// [`respond`] with extra header lines (each ending in CRLF).
pub fn respond_with<W: Write>(w: &mut W, status: u16, content_type: &str, body: &[u8], cache: &str, extra: &str) -> io::Result<()> {
    write!(
        w,
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: {cache}\r\n{extra}{SECURITY}Connection: close\r\n\r\n",
        reason(status),
        body.len()
    )?;
    w.write_all(body)?;
    w.flush()
}

pub fn respond_json<W: Write>(w: &mut W, status: u16, value: &Value) -> io::Result<()> {
    respond(w, status, "application/json", value.to_string().as_bytes(), "no-store")
}

pub fn respond_error<W: Write>(w: &mut W, status: u16, message: &str) -> io::Result<()> {
    respond_json(w, status, &serde_json::json!({ "error": message }))
}

/// An artifact is untrusted markup from a model. The CSP on the response itself puts it in an opaque
/// origin with no network (`sandbox` without `allow-same-origin`), so it is isolated even when
/// opened directly, not only when framed.
pub fn respond_artifact<W: Write>(w: &mut W, content_type: &str, body: &[u8]) -> io::Result<()> {
    write!(
        w,
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nContent-Security-Policy: sandbox allow-scripts; default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; font-src data:; media-src data:; frame-ancestors 'self'\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    w.write_all(body)?;
    w.flush()
}

/// A server-sent event stream. The head goes out once; every event is flushed on its own, because
/// a streaming UI is only as fast as the last flush.
pub struct Sse<W: Write> {
    writer: W,
}

impl<W: Write> Sse<W> {
    pub fn start(mut writer: W) -> io::Result<Self> {
        write!(
            writer,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nX-Accel-Buffering: no\r\n{SECURITY}Connection: close\r\n\r\n"
        )?;
        writer.flush()?;
        Ok(Self { writer })
    }

    /// `data` must be one line (compact JSON is).
    pub fn event(&mut self, name: &str, data: &str) -> io::Result<()> {
        debug_assert!(!data.contains('\n'));
        write!(self.writer, "event: {name}\ndata: {data}\n\n")?;
        self.writer.flush()
    }

    /// A frame the server already formatted.
    pub fn raw(&mut self, frame: &str) -> io::Result<()> {
        self.writer.write_all(frame.as_bytes())?;
        self.writer.flush()
    }

    pub fn ping(&mut self) -> io::Result<()> {
        self.writer.write_all(b": ping\n\n")?;
        self.writer.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_request_with_a_body_and_a_query() {
        let raw = b"POST /a%20b?q=caf%C3%A9&x=1 HTTP/1.1\r\nHost: h\r\nContent-Length: 2\r\n\r\n{}";
        let request = read_request(&mut &raw[..]).unwrap();
        assert_eq!(request.path, "/a b");
        assert_eq!(request.query_param("q").as_deref(), Some("café"));
        assert_eq!(request.body, b"{}");
    }

    #[test]
    fn refuses_chunked_and_oversized_bodies() {
        let chunked = b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
        assert!(matches!(read_request(&mut &chunked[..]), Err(HttpError::LengthRequired)));
        let big = format!("POST / HTTP/1.1\r\nContent-Length: {}\r\n\r\n", MAX_BODY + 1);
        assert!(matches!(read_request(&mut big.as_bytes()), Err(HttpError::TooLarge)));
    }

    #[test]
    fn a_head_that_never_ends_is_refused() {
        let mut raw = b"GET / HTTP/1.1\r\n".to_vec();
        raw.extend(std::iter::repeat_n(b'a', MAX_HEAD + 10));
        assert!(matches!(read_request(&mut &raw[..]), Err(HttpError::TooLarge)));
    }
}
