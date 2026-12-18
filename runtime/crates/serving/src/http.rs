// =============================================================================
// File: http.rs
// Description: A bounded HTTP/1.1 reader and writer over std::net, because the workspace has two
//              external crates and neither of them is a web server.
// Example: let request = HttpRequest::read_from(&mut stream, &HttpLimits::strict())?;
// =============================================================================

//! Everything a client sends is untrusted, and this module is the only place in the crate that
//! touches bytes from a socket. Four rules shape it, and each one is a bound checked before the
//! allocation it describes rather than after.
//!
//! **The request line, each header and the whole header block are bounded before they are read.**
//! The reader takes a byte at a time up to a declared maximum and refuses at the maximum, so a
//! client that never sends `\r\n` cannot make the server allocate.
//!
//! **The body's length is read from `Content-Length` and compared with the limit before a single
//! byte of it is taken.** A body announced as nine megabytes is refused at the header, not after
//! nine megabytes have arrived.
//!
//! **Chunked transfer is refused, not guessed.** `Transfer-Encoding: chunked` is a legal thing for
//! a client to send and this server does not read it; answering `411` is the honest response and
//! reading it as though `Content-Length` had been absent is not.
//!
//! **No `unwrap`, no indexing, no arithmetic that can wrap.** Every read is `.get(..)`, every
//! length is `checked_`, and the one cast is guarded.
//!
//! **A client that sends nothing is bounded in time as well as in bytes.** Added 2026-08-26. The
//! four bounds above are all bounds on *size*, and every one of them held while a client that
//! opened a connection and then said nothing kept the reader blocked in `read` for as long as it
//! cared to — which, over the single-threaded accept loop of [`crate::server::HttpServer`], is the
//! whole server stopped by one socket and no bytes at all. `HttpLimits::max_idle_millis` is the
//! fifth bound and the server applies it to the connection before it reads a byte.
//!
//! ## Why the tests use a socket
//!
//! A parser test that hands the parser a `Vec<u8>` is a test of a function, not of a server. The
//! tests in this crate bind a `TcpListener` on `127.0.0.1:0`, connect to it, write bytes and read
//! the answer — so a bug in how the reader handles a short read, a split header or a connection
//! that closes early is a bug the tests can find.

use crate::error::{ServingRefusal, ServingResult};
use std::io::{BufReader, IoSlice, Read, Write};

/// The bounds a reader is built with. There is no `Default`: a server whose limits nobody chose is
/// a server with whatever limits the last person to read the code assumed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HttpLimits {
    pub max_request_line_bytes: usize,
    pub max_header_bytes: usize,
    pub max_headers: usize,
    pub max_body_bytes: u64,
    /// How long one read or one write of a connection may make no progress before it is refused.
    ///
    /// A bound on **time**, which the four above are not. `0` means no bound and is a value a
    /// deployment has to write on purpose; nothing this crate ships answers `0`.
    pub max_idle_millis: u64,
}

impl HttpLimits {
    /// The limits this crate's own server runs with.
    ///
    /// A megabyte of body is enough for a conversation and small enough that a hundred concurrent
    /// requests cannot exhaust a host; the header bounds are the ones every proxy in common use
    /// already enforces, so a client that exceeds them was going to be refused anyway.
    ///
    /// **Ten seconds of silence, and the number is chosen against what is under the server rather
    /// than out of the air.** A client on a working link takes milliseconds to finish a request
    /// this size; ten seconds is three orders of magnitude of slack for a slow or lossy one, and it
    /// is still short beside the time one request spends in the model. It bounds the *gap between
    /// reads*, not the request, so a client that keeps sending is never cut off part-way through a
    /// legitimate body.
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            max_request_line_bytes: 8 * 1024,
            max_header_bytes: 16 * 1024,
            max_headers: 64,
            max_body_bytes: 1024 * 1024,
            max_idle_millis: 10_000,
        }
    }

    /// **Bytes of body a deployment allows per position of the context it was cut for.**
    ///
    /// Twenty-four. A prompt of `n` tokens has to fit in the body, and the worst case is a token
    /// whose text is non-ASCII and whose client escapes every character as `\uXXXX`: six bytes a
    /// character against roughly two and a half characters a token for Polish, which is about
    /// sixteen. Twenty-four leaves margin for the envelope and for a tokenizer that cuts finer,
    /// and a client sending plain UTF-8 has about seven times the room it needs.
    ///
    /// It is a number and not "no bound" on purpose: an unbounded body is a denial of service with
    /// one connection. What it is bound *by* is the thing that decides what can be served at all —
    /// the positions the cache was cut for — so a body this server refuses is a body it could
    /// never have answered.
    pub const BODY_BYTES_PER_POSITION: u64 = 24;

    /// **The transport bounds of a deployment cut for `context_window` positions.**
    ///
    /// [`Self::strict`]'s megabyte is a bound on a conversation and was the wrong bound for a
    /// prompt: `TF-P02-066` step 7 measured a hundred and thirty-one thousand tokens of context
    /// running on the device and found the API could not be asked for twenty thousand. The body
    /// now carries what the deployment can hold and the refusal comes from the cache or the
    /// model's own window rather than from the plumbing in front of them.
    ///
    /// Never below [`Self::strict`], so a deployment cut for a short context keeps the bound it
    /// has today rather than acquiring a tighter one.
    #[must_use]
    pub const fn carrying(context_window: usize) -> Self {
        let strict = Self::strict();
        let wanted = (context_window as u64).saturating_mul(Self::BODY_BYTES_PER_POSITION);
        let bytes = if wanted > strict.max_body_bytes {
            wanted
        } else {
            strict.max_body_bytes
        };
        strict.with_max_body_bytes(bytes)
    }

    /// The same bounds with a different body limit, for a deployment that serves longer prompts.
    #[must_use]
    pub const fn with_max_body_bytes(mut self, bytes: u64) -> Self {
        self.max_body_bytes = bytes;
        self
    }

    /// The same bounds with a different idle bound, for a deployment on a slower link — and for a
    /// test, which cannot afford to wait out the shipped one to prove the bound exists.
    #[must_use]
    pub const fn with_max_idle_millis(mut self, millis: u64) -> Self {
        self.max_idle_millis = millis;
        self
    }
}

/// **The head of one request** — request line and headers — read off a socket before any body
/// byte (S4d E4): the route, the media type and the credential are decided from it, so a graph
/// route can refuse, reserve and bound its body before the body is read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpHead {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
    /// Whether the request line named `HTTP/1.1` (and not `HTTP/1.0`).
    http11: bool,
    /// Whether every line of the head ended in exactly one CR LF. A head framed otherwise (a bare
    /// LF, which this reader accepts) is read, but never keeps its connection: a front that frames
    /// it differently would see another request boundary (critic review of `e0f2a4de`, M1).
    crlf: bool,
}

impl HttpHead {
    /// **Whether this request lets its connection carry another one** (keep-alive, K1 of
    /// `evidence/TF-P02-080/keepalive-20261013/README.md`): an HTTP/1.1 request whose `Connection`
    /// header names no `close` token. An HTTP/1.0 request never does, `Connection: keep-alive`
    /// included: this server keeps only HTTP/1.1's persistence.
    #[must_use]
    pub fn persistent(&self) -> bool {
        self.http11
            && self.crlf
            && !self
                .headers
                .iter()
                .filter(|(name, _)| name.eq_ignore_ascii_case("connection"))
                .flat_map(|(_, value)| value.split(','))
                .any(|token| token.trim().eq_ignore_ascii_case("close"))
    }

    #[must_use]
    pub fn method(&self) -> &str {
        &self.method
    }

    #[must_use]
    pub fn target(&self) -> &str {
        &self.target
    }

    /// The first value of a header, matched case-insensitively as the standard requires.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    /// The credential this head presented; see [`HttpRequest::bearer`].
    #[must_use]
    pub fn bearer(&self) -> &str {
        self.header("authorization")
            .and_then(|value| value.strip_prefix("Bearer "))
            .unwrap_or("")
    }

    /// The declared body length, `None` when there is no `Content-Length`.
    ///
    /// # Errors
    /// `MalformedHeader` for a value that is not a decimal `u64`.
    ///
    /// Only ASCII digits are a length (RFC 9112 §6.3: `u64::from_str` would also take `+40`); a
    /// second `Content-Length` is refused when the head is read.
    pub fn content_length(&self) -> ServingResult<Option<u64>> {
        self.header("content-length")
            .map(|value| {
                if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
                    return Err(ServingRefusal::MalformedHeader {
                        at: self.headers.len(),
                    });
                }
                value
                    .parse::<u64>()
                    .map_err(|_| ServingRefusal::MalformedHeader {
                        at: self.headers.len(),
                    })
            })
            .transpose()
    }

    /// Reads the request line and the headers, refusing at the first bound it crosses, and
    /// refuses a chunked body. Reads no body byte: the reader is left at the body's first byte.
    pub fn read_from<R: Read>(
        reader: &mut BufReader<R>,
        limits: &HttpLimits,
    ) -> ServingResult<Self> {
        let mut crlf = true;
        let mut line = read_line(
            reader,
            limits.max_request_line_bytes,
            "request line",
            &mut crlf,
        )?;
        // **One empty line before a request line is ignored** (RFC 9112 §2.2, a SHOULD; security
        // review of `896cdcc0`, L-c): a client may end its previous request's body with a stray
        // CR LF on a kept connection.
        if line.is_empty() {
            line = read_line(
                reader,
                limits.max_request_line_bytes,
                "request line",
                &mut crlf,
            )?;
        }
        let mut parts = line.split(' ');
        let (Some(method), Some(target), Some(version)) =
            (parts.next(), parts.next(), parts.next())
        else {
            return Err(ServingRefusal::MalformedRequestLine);
        };
        if parts.next().is_some() || method.is_empty() || target.is_empty() {
            return Err(ServingRefusal::MalformedRequestLine);
        }
        // One version, and a name this server does not answer on is a refusal rather than an
        // assumption that it meant 1.1.
        if version != "HTTP/1.1" && version != "HTTP/1.0" {
            return Err(ServingRefusal::UnsupportedHttpVersion {
                named: version.to_owned(),
            });
        }

        let mut headers: Vec<(String, String)> = Vec::new();
        let mut header_bytes = 0usize;
        loop {
            let line = read_line(reader, limits.max_header_bytes, "header", &mut crlf)?;
            if line.is_empty() {
                break;
            }
            header_bytes = header_bytes.checked_add(line.len()).ok_or(
                ServingRefusal::HeaderLimitExceeded {
                    limit: limits.max_header_bytes,
                },
            )?;
            if header_bytes > limits.max_header_bytes {
                return Err(ServingRefusal::HeaderLimitExceeded {
                    limit: limits.max_header_bytes,
                });
            }
            if headers.len() >= limits.max_headers {
                return Err(ServingRefusal::HeaderLimitExceeded {
                    limit: limits.max_headers,
                });
            }
            let Some((name, value)) = line.split_once(':') else {
                return Err(ServingRefusal::MalformedHeader { at: headers.len() });
            };
            if name.is_empty() || name.contains(char::is_whitespace) {
                return Err(ServingRefusal::MalformedHeader { at: headers.len() });
            }
            // Optional whitespace is SP and HTAB only (RFC 9112 §5.1): `str::trim` would also take
            // Unicode spaces, and with them a value a front reads differently.
            headers.push((name.to_owned(), value.trim_matches([' ', '\t']).to_owned()));
        }

        // Chunked transfer is a thing a client may legally send and a thing this server does not
        // read. Saying so is the honest answer; treating it as "no body" is not. **Any**
        // `Transfer-Encoding`, an empty one included, is refused: once a connection carries a
        // second request, a header a front reads one way and this server another is a request
        // boundary the two disagree on (critic review of `e0f2a4de`, M1).
        if headers
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case("transfer-encoding"))
        {
            return Err(ServingRefusal::BodyLengthNotDeclared);
        }
        // One `Content-Length` (RFC 9112 §6.3): two are refused, equal or not, for the same reason.
        if headers
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case("content-length"))
            .count()
            > 1
        {
            return Err(ServingRefusal::MalformedHeader { at: headers.len() });
        }
        Ok(Self {
            method: method.to_owned(),
            target: target.to_owned(),
            headers,
            http11: version == "HTTP/1.1",
            crlf,
        })
    }
}

/// One request, read off a socket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpRequest {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpRequest {
    #[must_use]
    pub fn method(&self) -> &str {
        &self.method
    }

    #[must_use]
    pub fn target(&self) -> &str {
        &self.target
    }

    #[must_use]
    pub fn headers(&self) -> &[(String, String)] {
        &self.headers
    }

    #[must_use]
    pub fn body(&self) -> &[u8] {
        &self.body
    }

    /// The first value of a header, matched case-insensitively as the standard requires.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    /// Reads one request, refusing at the first bound it crosses.
    pub fn read_from<R: Read>(source: &mut R, limits: &HttpLimits) -> ServingResult<Self> {
        let mut reader = BufReader::new(source);
        let head = HttpHead::read_from(&mut reader, limits)?;
        Self::with_body(head, &mut reader, limits)
    }

    /// Reads the body a head declared, under `limits.max_body_bytes`, from the reader the head was
    /// read with (it may already hold the body's first bytes).
    pub fn with_body<R: Read>(
        head: HttpHead,
        reader: &mut BufReader<R>,
        limits: &HttpLimits,
    ) -> ServingResult<Self> {
        let body = match head.content_length()? {
            None => Vec::new(),
            Some(length) => {
                // The comparison happens **before** the allocation it describes.
                if length > limits.max_body_bytes {
                    return Err(ServingRefusal::BodyTooLarge {
                        bytes: length,
                        limit: limits.max_body_bytes,
                    });
                }
                let capacity =
                    usize::try_from(length).map_err(|_| ServingRefusal::BodyTooLarge {
                        bytes: length,
                        limit: limits.max_body_bytes,
                    })?;
                let mut body = vec![0_u8; capacity];
                match reader.read_exact(&mut body) {
                    Ok(()) => body,
                    Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                        return Err(ServingRefusal::BodyTruncated {
                            expected: length,
                            received: 0,
                        });
                    }
                    Err(error) => {
                        return Err(ServingRefusal::Transport {
                            at: "body",
                            kind: error.kind(),
                        });
                    }
                }
            }
        };
        let HttpHead {
            method,
            target,
            headers,
            ..
        } = head;
        Ok(Self {
            method,
            target,
            headers,
            body,
        })
    }

    /// The credential this request presented, from the `Authorization` header.
    ///
    /// Only the `Bearer` scheme, and a scheme this server does not know is treated as no credential
    /// rather than as an opaque one: passing an unknown scheme's material to a verifier would be
    /// this code deciding what a scheme it does not understand means.
    #[must_use]
    pub fn bearer(&self) -> &str {
        self.header("authorization")
            .and_then(|value| value.strip_prefix("Bearer "))
            .unwrap_or("")
    }
}

/// One answer, written to a socket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpResponse {
    status: u16,
    reason: &'static str,
    content_type: &'static str,
    body: Vec<u8>,
    /// **Seconds a client is told to wait before asking again**, written as `Retry-After`.
    ///
    /// A number and not a string: the header is produced from it here, so nothing a caller holds
    /// can become header text. See [`crate::error::ServingRefusal::retry_after_seconds`].
    retry_after: Option<u32>,
    /// Whether the connection stays open for another request after this answer (keep-alive,
    /// K1): `Connection: keep-alive` instead of `Connection: close`.
    persistent: bool,
    /// **A licence notice the model's answers carry**, written as `X-Tenta-Model-License`. A static string, so nothing a request holds can become header text.
    license: Option<&'static str>,
    /// The seed and the audio length of a voice answer, written as `X-Tenta-Seed` and `X-Tenta-Audio-Seconds` (numbers, so nothing a request holds can become header text).
    voice_notes: (Option<u64>, Option<u64>),
    /// **An answer whose body is still being made** (a voice's patches as they are spoken): no `Content-Length`, and
    /// `Connection: close` ends the body, as an event stream's does.
    open_length: bool,
}

impl HttpResponse {
    #[must_use]
    pub fn json(status: u16, reason: &'static str, body: String) -> Self {
        Self {
            status,
            reason,
            content_type: "application/json",
            body: body.into_bytes(),
            retry_after: None,
            persistent: false,
            license: None,
            voice_notes: (None, None),
            open_length: false,
        }
    }

    /// A `200` whose body is `body` under `content_type` (the speech route's five formats).
    #[must_use]
    pub fn of(content_type: &'static str, body: String) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type,
            body: body.into_bytes(),
            retry_after: None,
            persistent: false,
            license: None,
            voice_notes: (None, None),
            open_length: false,
        }
    }

    /// A `200` whose body is the bytes `body` under `content_type` (the speech route's audio).
    #[must_use]
    pub fn bytes(content_type: &'static str, body: Vec<u8>) -> Self {
        Self {
            status: 200,
            reason: "OK",
            content_type,
            body,
            retry_after: None,
            persistent: false,
            license: None,
            voice_notes: (None, None),
            open_length: false,
        }
    }

    /// The same answer, carrying the licence notice `license` (`X-Tenta-Model-License`), when there is one.
    #[must_use]
    pub const fn with_license(mut self, license: Option<&'static str>) -> Self {
        self.license = license;
        self
    }

    /// The same answer, carrying the seed and the audio length (milliseconds) of a voice answer, when there are any.
    #[must_use]
    pub const fn with_voice_notes(mut self, seed: Option<u64>, audio_millis: Option<u64>) -> Self {
        self.voice_notes = (seed, audio_millis);
        self
    }

    /// **The same answer as the head of a body still being made**: `write_to` writes no `Content-Length` and
    /// `Connection: close`, and what this answer holds is the body's first part; the rest is written after it as it is
    /// made, and closing the connection ends it.
    #[must_use]
    pub const fn open_length(mut self) -> Self {
        self.open_length = true;
        self.persistent = false;
        self
    }

    /// The same answer, telling the client the connection stays open (`keep`) or closes.
    #[must_use]
    pub const fn keeping_alive(mut self, keep: bool) -> Self {
        self.persistent = keep;
        self
    }

    /// The same answer, with a `Retry-After` of `seconds`.
    #[must_use]
    pub const fn retrying_after(mut self, seconds: u32) -> Self {
        self.retry_after = Some(seconds);
        self
    }

    /// The seconds this answer's `Retry-After` names, if it has one.
    #[must_use]
    pub const fn retry_after(&self) -> Option<u32> {
        self.retry_after
    }

    #[must_use]
    pub const fn status(&self) -> u16 {
        self.status
    }

    #[must_use]
    pub fn body(&self) -> &[u8] {
        &self.body
    }

    /// Writes the answer. Every header this writes is one this code produced: nothing from the
    /// request is echoed back, so a header-injection attempt has nothing to inject into.
    pub fn write_to<W: Write>(&self, sink: &mut W) -> ServingResult<()> {
        let retry_after = self
            .retry_after
            .map_or_else(String::new, |seconds| format!("Retry-After: {seconds}\r\n"));
        let license = self.license.map_or_else(String::new, |notice| {
            format!("X-Tenta-Model-License: {notice}\r\n")
        });
        let notes = {
            let (seed, millis) = self.voice_notes;
            let seed = seed.map_or_else(String::new, |n| format!("X-Tenta-Seed: {n}\r\n"));
            let seconds = millis.map_or_else(String::new, |ms| {
                format!("X-Tenta-Audio-Seconds: {}.{:03}\r\n", ms / 1000, ms % 1000)
            });
            format!("{seed}{seconds}")
        };
        let length = if self.open_length {
            String::new()
        } else {
            format!("Content-Length: {}\r\n", self.body.len())
        };
        let head = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\n{length}{retry_after}{license}{notes}Connection: {}\r\n\r\n",
            self.status,
            self.reason,
            self.content_type,
            connection_token(self.persistent)
        );
        // **Head and body in one vectored write** (TF-P02-080 HTTP overhead, 2026-10-13): two
        // writes cost a second system call, and a socket under Nagle's rule held the body's small
        // segment until the head's was acknowledged. A short write continues where it stopped.
        let head = head.as_bytes();
        let mut slices = [IoSlice::new(head), IoSlice::new(&self.body)];
        let mut pending = &mut slices[..];
        IoSlice::advance_slices(&mut pending, 0);
        let mut written = 0_usize;
        while !pending.is_empty() {
            let failed = |kind| ServingRefusal::Transport {
                at: if written < head.len() {
                    "response head"
                } else {
                    "response body"
                },
                kind,
            };
            match sink.write_vectored(pending) {
                Ok(0) => return Err(failed(std::io::ErrorKind::WriteZero)),
                Ok(n) => {
                    written += n;
                    IoSlice::advance_slices(&mut pending, n);
                }
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(failed(error.kind())),
            }
        }
        sink.flush().map_err(|error| ServingRefusal::Transport {
            at: "response flush",
            kind: error.kind(),
        })
    }
}

/// The `Connection` header's value of an answer: `keep-alive` when the connection carries another
/// request after it, `close` otherwise (every answer before keep-alive, byte for byte).
pub(crate) const fn connection_token(persistent: bool) -> &'static str {
    if persistent { "keep-alive" } else { "close" }
}

/// Reads one CRLF-terminated line, refusing at `limit` bytes.
///
/// Byte at a time rather than `read_line`, because `read_line` has no bound and a client that never
/// sends a newline would otherwise decide how much memory this process uses.
///
/// `crlf` is cleared unless the line ends in exactly one CR before its LF (a bare LF, or an end of
/// stream, is read but recorded).
fn read_line<R: Read>(
    reader: &mut BufReader<R>,
    limit: usize,
    what: &'static str,
    crlf: &mut bool,
) -> ServingResult<String> {
    let mut line: Vec<u8> = Vec::new();
    let mut ended = false;
    loop {
        let mut byte = [0_u8; 1];
        match reader.read(&mut byte) {
            Ok(0) => {
                if line.is_empty() {
                    return Err(ServingRefusal::Transport {
                        at: what,
                        kind: std::io::ErrorKind::UnexpectedEof,
                    });
                }
                break;
            }
            Ok(_) => {}
            Err(error) => {
                return Err(ServingRefusal::Transport {
                    at: what,
                    kind: error.kind(),
                });
            }
        }
        let Some(read) = byte.first().copied() else {
            return Err(ServingRefusal::Transport {
                at: what,
                kind: std::io::ErrorKind::UnexpectedEof,
            });
        };
        if read == b'\n' {
            ended = true;
            break;
        }
        if line.len() >= limit {
            return Err(if what == "request line" {
                ServingRefusal::MalformedRequestLine
            } else {
                ServingRefusal::HeaderLimitExceeded { limit }
            });
        }
        line.push(read);
    }
    if !ended || line.last() != Some(&b'\r') {
        *crlf = false;
    }
    // The line's own CR, one; any other CR is a bare CR inside the line.
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    // **No control byte but HTAB in a request line or a header line** (RFC 9112 §2.2, §5.5;
    // security review of `896cdcc0`, M1): a bare CR, NUL, VT, FF or any other control byte (DEL
    // included) is refused rather than read, because a front that splits or trims on it frames
    // a different request than this server does — on a kept connection, a smuggled one.
    if line
        .iter()
        .any(|byte| (*byte < 0x20 && *byte != b'\t') || *byte == 0x7f)
    {
        return Err(match what {
            "request line" => ServingRefusal::MalformedRequestLine,
            _ => ServingRefusal::MalformedHeader { at: 0 },
        });
    }
    String::from_utf8(line).map_err(|_| match what {
        "request line" => ServingRefusal::MalformedRequestLine,
        _ => ServingRefusal::MalformedHeader { at: 0 },
    })
}

/// How much earlier than its armed deadline a socket read may report `TimedOut`. A Windows socket timeout is kept
/// by the system clock tick and has been seen to fire a few milliseconds early, so a read that timed out within
/// this much of its deadline has met the deadline: it is answered `408`, not as a transport fault (`500`).
pub(crate) const OS_TIMEOUT_EARLY: std::time::Duration = std::time::Duration::from_millis(50);

/// **A connection read under an optional whole-phase deadline** (S4d E5; critic review of
/// `d4a44280`, finding 1). Without a deadline every read is the socket's own, under the idle bound
/// [`crate::server::HttpServer`] set on it — byte for byte what the JSON routes always read. With
/// one, **every** read waits at most the time left (or the idle bound when that is shorter) and a
/// read after the deadline fails with `TimedOut` before it touches the socket, so a client that
/// trickles a byte just inside the idle bound is cut at the deadline however long its head is.
pub(crate) struct DeadlineReader<'s> {
    stream: &'s mut std::net::TcpStream,
    deadline: Option<std::time::Instant>,
    idle: Option<std::time::Duration>,
    /// **Bytes of this request that an earlier request's reader already took off the socket**
    /// (a pipelining client, keep-alive K7), served before the socket is read; at most one
    /// reader buffer. `carried` is how many of them have been served.
    carry: Vec<u8>,
    carried: usize,
}

impl<'s> DeadlineReader<'s> {
    /// A reader over `stream` whose socket already carries `idle` as its read timeout.
    pub(crate) fn new(
        stream: &'s mut std::net::TcpStream,
        idle: Option<std::time::Duration>,
    ) -> Self {
        Self {
            stream,
            deadline: None,
            idle,
            carry: Vec::new(),
            carried: 0,
        }
    }

    /// The same reader, serving `carry` — bytes an earlier request on this connection read past
    /// its own end — before any byte of the socket (K7).
    pub(crate) fn carrying(mut self, carry: Vec<u8>) -> Self {
        self.carry = carry;
        self.carried = 0;
        self
    }

    /// Puts every later read under `deadline`, or (with `None`) back under the idle bound alone,
    /// restoring the socket's read timeout.
    pub(crate) fn set_deadline(
        &mut self,
        deadline: Option<std::time::Instant>,
    ) -> std::io::Result<()> {
        self.deadline = deadline;
        if deadline.is_none() {
            self.stream.set_read_timeout(self.idle)?;
        }
        Ok(())
    }

    /// The deadline every read is under, if any.
    pub(crate) const fn deadline(&self) -> Option<std::time::Instant> {
        self.deadline
    }

    /// The connection, for an interim response (`100 Continue`) written between head and body.
    pub(crate) fn stream(&mut self) -> &mut std::net::TcpStream {
        self.stream
    }
}

impl Read for DeadlineReader<'_> {
    fn read(&mut self, into: &mut [u8]) -> std::io::Result<usize> {
        // Carried bytes are already received: they are served whatever the deadline, and touch no
        // socket.
        if let Some(carried) = self
            .carry
            .get(self.carried..)
            .filter(|left| !left.is_empty())
        {
            let n = carried.len().min(into.len());
            if let (Some(to), Some(from)) = (into.get_mut(..n), carried.get(..n)) {
                to.copy_from_slice(from);
            }
            self.carried += n;
            return Ok(n);
        }
        if let Some(deadline) = self.deadline {
            let Some(left) = deadline
                .checked_duration_since(std::time::Instant::now())
                .filter(|left| !left.is_zero())
            else {
                return Err(std::io::ErrorKind::TimedOut.into());
            };
            let wait = self.idle.map_or(left, |idle| idle.min(left));
            self.stream.set_read_timeout(Some(wait))?;
        }
        self.stream.read(into)
    }
}

/// **What a request's reader holds past the request's own end** (keep-alive, K7): the bytes its
/// buffer took off the socket and the carried bytes it has not served yet, in the order the client
/// sent them — the beginning of the next request of a pipelining client. Empty (and unallocated)
/// for a client that waits for each answer.
pub(crate) fn leftover(reader: BufReader<DeadlineReader<'_>>) -> Vec<u8> {
    let buffered = reader.buffer();
    let unserved = reader
        .get_ref()
        .carry
        .get(reader.get_ref().carried..)
        .unwrap_or_default();
    if buffered.is_empty() && unserved.is_empty() {
        return Vec::new();
    }
    let mut kept = Vec::with_capacity(buffered.len() + unserved.len());
    kept.extend_from_slice(buffered);
    kept.extend_from_slice(unserved);
    kept
}

/// **A connection written under a whole-answer deadline** (critic review of `d4a44280`,
/// finding 1): every write waits at most the time left (or the idle bound when shorter), and a
/// write after the deadline fails with `TimedOut` before it touches the socket, so a client that
/// reads a byte just inside the idle bound cannot hold the loop for the length of a large answer.
pub(crate) struct DeadlineWriter<'s> {
    stream: &'s mut std::net::TcpStream,
    deadline: std::time::Instant,
    idle: Option<std::time::Duration>,
}

impl<'s> DeadlineWriter<'s> {
    /// A writer over `stream` that must finish before `deadline`.
    pub(crate) fn new(
        stream: &'s mut std::net::TcpStream,
        deadline: std::time::Instant,
        idle: Option<std::time::Duration>,
    ) -> Self {
        Self {
            stream,
            deadline,
            idle,
        }
    }

    fn arm(&mut self) -> std::io::Result<()> {
        let Some(left) = self
            .deadline
            .checked_duration_since(std::time::Instant::now())
            .filter(|left| !left.is_zero())
        else {
            return Err(std::io::ErrorKind::TimedOut.into());
        };
        let wait = self.idle.map_or(left, |idle| idle.min(left));
        self.stream.set_write_timeout(Some(wait))
    }
}

impl Write for DeadlineWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.arm()?;
        self.stream.write(bytes)
    }

    fn write_vectored(&mut self, slices: &[std::io::IoSlice<'_>]) -> std::io::Result<usize> {
        self.arm()?;
        self.stream.write_vectored(slices)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.stream.flush()
    }
}

impl Drop for DeadlineWriter<'_> {
    fn drop(&mut self) {
        // Back to the idle bound alone; a failure leaves a connection that is closed next anyway.
        let _restored = self.stream.set_write_timeout(self.idle);
    }
}

/// **The most a refused connection is drained, in bytes and in time** (critic review of
/// `d4a44280`, finding 3): the graph transport bound, and one second.
pub(crate) const LINGER_BYTES: u64 = (64 << 20) + 4096;

/// How long a refused connection is drained at most.
pub(crate) const LINGER: std::time::Duration = std::time::Duration::from_secs(1);

/// **How long a drained connection may stay silent before it is closed** (critic review of
/// `a9a65652`, finding 4): a client that is sending its body keeps the drain going up to
/// [`LINGER`]; one that sends nothing — it waits for `100 Continue`, or never meant to send —
/// holds the loop for at most this, not a whole second on top of the head's deadline.
pub(crate) const LINGER_IDLE: std::time::Duration = std::time::Duration::from_millis(100);

/// **A lingering close after a refusal written before the body was read** (critic review of
/// `d4a44280`, finding 3). Closing a socket whose receive queue still holds unread body bytes
/// makes the kernel answer with a reset, and a client that is still sending then loses the status
/// that was written to it. So the write half is shut first — the client reads the refusal and end
/// of file — and what the client still sends is read into a fixed stack buffer and discarded, until
/// it closes, falls silent for [`LINGER_IDLE`], or [`LINGER_BYTES`] or [`LINGER`] pass, whichever
/// comes first. The caller lingers only when the head declared body bytes. Nothing is allocated.
pub(crate) fn linger(stream: &mut std::net::TcpStream) {
    let _shut = stream.shutdown(std::net::Shutdown::Write);
    let until = std::time::Instant::now() + LINGER;
    let mut drained = 0_u64;
    let mut sink = [0_u8; 8192];
    while drained < LINGER_BYTES {
        let Some(left) = until
            .checked_duration_since(std::time::Instant::now())
            .filter(|left| !left.is_zero())
        else {
            return;
        };
        if stream
            .set_read_timeout(Some(left.min(LINGER_IDLE)))
            .is_err()
        {
            return;
        }
        match stream.read(&mut sink) {
            Ok(0) | Err(_) => return,
            Ok(read) => drained = drained.saturating_add(read as u64),
        }
    }
}

/// **Reads exactly `into.len()` body bytes before `deadline`** (S4d E5, the interim whole-request
/// deadline): every read waits at most the time left, and at most the idle bound when that is
/// shorter, so a sender that trickles bytes is refused when the deadline passes however often it
/// sends. Fail-closed: the deadline is checked before every read, and the connection is put back
/// under the idle bound alone on every path.
///
/// `received` is how many bytes of the body were read before this call, for the truncation
/// refusal's figure; `expected` is the whole declared length.
///
/// # Errors
/// `RequestDeadlineExceeded` once the deadline passes; `BodyTruncated` when the sender closes
/// early; `Transport` for an idle gap or any other socket failure.
pub(crate) fn read_body_before(
    reader: &mut BufReader<DeadlineReader<'_>>,
    into: &mut [u8],
    deadline: std::time::Instant,
    received: u64,
    expected: u64,
) -> ServingResult<()> {
    let outcome = reader
        .get_mut()
        .set_deadline(Some(deadline))
        .map_err(|error| ServingRefusal::Transport {
            at: "read deadline",
            kind: error.kind(),
        })
        .and_then(|()| read_until_deadline(reader, into, deadline, received, expected));
    let restored = reader.get_mut().set_deadline(None);
    let () = outcome?;
    restored.map_err(|error| ServingRefusal::Transport {
        at: "read deadline",
        kind: error.kind(),
    })
}

fn read_until_deadline(
    reader: &mut BufReader<DeadlineReader<'_>>,
    into: &mut [u8],
    deadline: std::time::Instant,
    received: u64,
    expected: u64,
) -> ServingResult<()> {
    let mut filled = 0_usize;
    while filled < into.len() {
        match reader.read(into.get_mut(filled..).unwrap_or_default()) {
            Ok(0) => {
                return Err(ServingRefusal::BodyTruncated {
                    expected,
                    received: received.saturating_add(filled as u64),
                });
            }
            Ok(read) => filled += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) && std::time::Instant::now() + OS_TIMEOUT_EARLY >= deadline =>
            {
                return Err(ServingRefusal::RequestDeadlineExceeded {
                    at: "body",
                    received: received.saturating_add(filled as u64),
                    expected,
                });
            }
            Err(error) => {
                return Err(ServingRefusal::Transport {
                    at: "body",
                    kind: error.kind(),
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod write_tests {
    use super::HttpResponse;
    use crate::error::ServingRefusal;
    use std::io::{ErrorKind, IoSlice, Write};

    const HEAD: &[u8] =
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: \
          close\r\n\r\n";

    /// A sink that takes at most `per_call` bytes a call, answers `Interrupted` every other
    /// call when asked to, and fails for good once `fail_after` bytes are in.
    struct Sink {
        bytes: Vec<u8>,
        calls: usize,
        per_call: usize,
        interrupt: bool,
        fail_after: Option<(usize, ErrorKind)>,
    }

    impl Sink {
        fn new(per_call: usize) -> Self {
            Self {
                bytes: Vec::new(),
                calls: 0,
                per_call,
                interrupt: false,
                fail_after: None,
            }
        }

        fn take(&mut self, slices: &[&[u8]]) -> std::io::Result<usize> {
            self.calls += 1;
            if self.interrupt && self.calls % 2 == 1 {
                return Err(ErrorKind::Interrupted.into());
            }
            if let Some((limit, kind)) = self.fail_after
                && self.bytes.len() >= limit
            {
                return Err(kind.into());
            }
            let mut room = self.per_call;
            if let Some((limit, _)) = self.fail_after {
                room = room.min(limit - self.bytes.len());
            }
            let mut taken = 0;
            for slice in slices {
                let n = slice.len().min(room - taken);
                self.bytes.extend_from_slice(&slice[..n]);
                taken += n;
            }
            Ok(taken)
        }
    }

    impl Write for Sink {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.take(&[bytes])
        }

        fn write_vectored(&mut self, slices: &[IoSlice<'_>]) -> std::io::Result<usize> {
            let slices: Vec<&[u8]> = slices.iter().map(|slice| &**slice).collect();
            self.take(&slices)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn answer() -> HttpResponse {
        HttpResponse::json(200, "OK", "{\"ok\":true}".to_owned())
    }

    fn whole() -> Vec<u8> {
        [HEAD, b"{\"ok\":true}"].concat()
    }

    #[test]
    fn head_and_body_go_in_one_write() {
        let mut sink = Sink::new(usize::MAX);
        answer().write_to(&mut sink).expect("written");
        assert_eq!(sink.bytes, whole());
        assert_eq!(sink.calls, 1);
    }

    /// **A model's licence notice is a header of its answer and nothing else changes**: the head names it between the length and the
    /// connection, and an answer without one is the bytes it was.
    ///
    /// **Mutation caught:** `with_license` ignored (no header), or the header written for `None`.
    #[test]
    fn a_licence_notice_is_one_header_of_the_answer() {
        let mut plain = Sink::new(usize::MAX);
        answer()
            .with_license(None)
            .write_to(&mut plain)
            .expect("written");
        assert_eq!(plain.bytes, whole());
        let mut noticed = Sink::new(usize::MAX);
        answer()
            .with_license(Some("OpenRAIL-M"))
            .write_to(&mut noticed)
            .expect("written");
        let text = String::from_utf8(noticed.bytes).expect("text");
        assert!(text.contains("\r\nX-Tenta-Model-License: OpenRAIL-M\r\nConnection: "));
        assert_eq!(text.matches("X-Tenta-Model-License").count(), 1);
    }

    /// **A voice answer names its seed and its audio length in two headers** that are numbers formatted here.
    ///
    /// **Mutation caught:** the milliseconds written as whole seconds, or a header for a note that is `None`.
    #[test]
    fn a_voice_answer_names_its_seed_and_length() {
        let mut sink = Sink::new(usize::MAX);
        answer()
            .with_voice_notes(Some(7), Some(8_140))
            .write_to(&mut sink)
            .expect("written");
        let text = String::from_utf8(sink.bytes).expect("text");
        assert!(
            text.contains("\r\nX-Tenta-Seed: 7\r\nX-Tenta-Audio-Seconds: 8.140\r\nConnection: ")
        );
        let mut bare = Sink::new(usize::MAX);
        answer()
            .with_voice_notes(None, None)
            .write_to(&mut bare)
            .expect("written");
        assert_eq!(bare.bytes, whole());
    }

    /// **An answer still being made names no length and closes its connection**, its first part after the head.
    ///
    /// **Mutation caught:** a `Content-Length` of the first part (the client would stop after it), or keep-alive.
    #[test]
    fn an_open_length_answer_names_no_length_and_closes() {
        let mut sink = Sink::new(usize::MAX);
        HttpResponse::bytes("audio/wav", b"RIFF".to_vec())
            .keeping_alive(true)
            .open_length()
            .write_to(&mut sink)
            .expect("written");
        let text = String::from_utf8(sink.bytes).expect("text");
        assert!(!text.contains("Content-Length"));
        assert!(text.ends_with("Connection: close\r\n\r\nRIFF"));
    }

    #[test]
    fn short_and_interrupted_writes_continue_where_they_stopped() {
        for per_call in [1, 3, HEAD.len() - 1, HEAD.len(), HEAD.len() + 1, 1000] {
            for interrupt in [false, true] {
                let mut sink = Sink::new(per_call);
                sink.interrupt = interrupt;
                answer().write_to(&mut sink).expect("written");
                assert_eq!(sink.bytes, whole(), "{per_call} {interrupt}");
            }
        }
        // An empty body is the head alone, still one call.
        let mut sink = Sink::new(usize::MAX);
        HttpResponse::json(204, "No Content", String::new())
            .write_to(&mut sink)
            .expect("written");
        assert!(
            sink.bytes
                .ends_with(b"Content-Length: 0\r\nConnection: close\r\n\r\n")
        );
        assert_eq!(sink.calls, 1);
    }

    #[test]
    fn a_failed_write_names_the_part_it_stopped_in() {
        let at = |limit: usize, kind: ErrorKind| {
            let mut sink = Sink::new(7);
            sink.fail_after = Some((limit, kind));
            match answer().write_to(&mut sink) {
                Err(ServingRefusal::Transport { at, kind }) => (at, kind),
                other => panic!("{other:?}"),
            }
        };
        assert_eq!(
            at(0, ErrorKind::BrokenPipe),
            ("response head", ErrorKind::BrokenPipe)
        );
        assert_eq!(
            at(HEAD.len() - 1, ErrorKind::TimedOut),
            ("response head", ErrorKind::TimedOut)
        );
        assert_eq!(
            at(HEAD.len(), ErrorKind::TimedOut),
            ("response body", ErrorKind::TimedOut)
        );
        assert_eq!(
            at(HEAD.len() + 4, ErrorKind::BrokenPipe),
            ("response body", ErrorKind::BrokenPipe)
        );
    }

    #[test]
    fn a_sink_that_takes_nothing_is_a_write_zero() {
        let mut sink = Sink::new(0);
        assert!(matches!(
            answer().write_to(&mut sink),
            Err(ServingRefusal::Transport {
                at: "response head",
                kind: ErrorKind::WriteZero
            })
        ));
    }
}

#[cfg(test)]
mod keep_alive_tests {
    use super::{BufReader, DeadlineReader, HttpHead, HttpLimits, HttpResponse, leftover};
    use std::io::{Read, Write};

    fn head(text: &str) -> HttpHead {
        HttpHead::read_from(&mut BufReader::new(text.as_bytes()), &HttpLimits::strict())
            .expect("a head")
    }

    /// **Only an HTTP/1.1 request without a `close` token keeps its connection** (K1). Mutations:
    /// treat HTTP/1.0 as persistent, or ignore a `close` among several tokens: a row fails.
    #[test]
    fn persistence_is_http11_without_a_close_token() {
        for (request, persistent) in [
            ("GET / HTTP/1.1\r\n\r\n", true),
            ("GET / HTTP/1.1\r\nConnection: keep-alive\r\n\r\n", true),
            ("GET / HTTP/1.1\r\nConnection: close\r\n\r\n", false),
            (
                "GET / HTTP/1.1\r\nconnection: Keep-Alive, CLOSE\r\n\r\n",
                false,
            ),
            (
                "GET / HTTP/1.1\r\nConnection: upgrade\r\nConnection: close\r\n\r\n",
                false,
            ),
            ("GET / HTTP/1.0\r\n\r\n", false),
            ("GET / HTTP/1.0\r\nConnection: keep-alive\r\n\r\n", false),
            ("GET / HTTP/1.1\nHost: x\r\n\r\n", false),
            ("GET / HTTP/1.1\r\nHost: x\n\r\n", false),
        ] {
            assert_eq!(head(request).persistent(), persistent, "{request:?}");
        }
    }

    /// **Framing a front could read differently is refused** (critic review of `e0f2a4de`, M1):
    /// two `Content-Length` headers (equal or not), a length that is not plain digits, and any
    /// `Transfer-Encoding`, an empty one included. Mutations: take the first length, accept `+`,
    /// or let an empty `Transfer-Encoding` pass: a row is read.
    #[test]
    fn ambiguous_framing_is_refused() {
        let limits = HttpLimits::strict();
        let read = |text: &str| HttpHead::read_from(&mut BufReader::new(text.as_bytes()), &limits);
        for refused in [
            "POST / HTTP/1.1\r\nContent-Length: 0\r\nContent-Length: 40\r\n\r\n",
            "POST / HTTP/1.1\r\nContent-Length: 4\r\ncontent-length: 4\r\n\r\n",
            "POST / HTTP/1.1\r\nTransfer-Encoding:\r\n\r\n",
            "POST / HTTP/1.1\r\nTransfer-Encoding: identity\r\n\r\n",
        ] {
            assert!(read(refused).is_err(), "{refused:?}");
        }
        for (value, length) in [
            ("+40", None),
            ("-1", None),
            ("", None),
            ("4 0", None),
            ("40", Some(40)),
        ] {
            let head = read(&format!(
                "POST / HTTP/1.1\r\nContent-Length: {value}\r\n\r\n"
            ))
            .expect("a head");
            assert_eq!(head.content_length().ok().flatten(), length, "{value:?}");
            assert_eq!(head.content_length().is_ok(), length.is_some(), "{value:?}");
        }
    }

    /// **No control byte but HTAB in a request line or a header line** (security review of
    /// `896cdcc0`, M1): a bare CR, NUL, VT, FF, ESC or DEL anywhere in a line is refused; HTAB in
    /// a value is read; optional whitespace is SP and HTAB only; one empty line before the request
    /// line is ignored, two are not. Mutations: accept a bare CR, accept NUL, trim with
    /// `str::trim`, or refuse the leading empty line: a row fails.
    #[test]
    fn control_bytes_are_refused_and_one_leading_empty_line_ignored() {
        let limits = HttpLimits::strict();
        let read = |text: &str| HttpHead::read_from(&mut BufReader::new(text.as_bytes()), &limits);
        for refused in [
            "POST / HTTP/1.1\r\nX-A: a\rContent-Length: 40\r\n\r\n",
            "POST / HTTP/1.1\r\nX-A: a\rTransfer-Encoding: chunked\r\n\r\n",
            "POST / HTTP/1.1\r\nX-A: a\0b\r\n\r\n",
            "POST / HTTP/1.1\r\nContent-Length: 5\u{0b}\r\n\r\n",
            "POST / HTTP/1.1\r\nX-A: a\u{0c}\r\n\r\n",
            "POST / HTTP/1.1\r\nX-A: a\u{1b}\r\n\r\n",
            "POST / HTTP/1.1\r\nX-A: a\u{7f}\r\n\r\n",
            "POST / HTTP/1.1\r\nHost: x\r\r\n\r\n",
            "POST /\0 HTTP/1.1\r\n\r\n",
            "POST /a\rb HTTP/1.1\r\n\r\n",
            "\r\n\r\nPOST / HTTP/1.1\r\n\r\n",
        ] {
            assert!(read(refused).is_err(), "{refused:?}");
        }
        let head = read("\r\nPOST / HTTP/1.1\r\nX-A:\t a \t\r\nContent-Length: 4\r\n\r\n")
            .expect("one leading empty line is ignored");
        assert_eq!(head.header("x-a"), Some("a"));
        assert_eq!(head.content_length().ok().flatten(), Some(4));
        assert!(head.persistent());
        let spaced = read("POST / HTTP/1.1\r\nX-A: \u{a0}a\u{a0}\r\n\r\n").expect("read");
        assert_eq!(
            spaced.header("x-a"),
            Some("\u{a0}a\u{a0}"),
            "only SP and HTAB are trimmed"
        );
    }

    /// An answer says `keep-alive` only when asked; the default is `close`, byte for byte.
    #[test]
    fn an_answer_names_its_connection() {
        let mut kept = Vec::new();
        HttpResponse::json(200, "OK", "{}".to_owned())
            .keeping_alive(true)
            .write_to(&mut kept)
            .expect("written");
        assert!(String::from_utf8_lossy(&kept).contains("\r\nConnection: keep-alive\r\n\r\n{}"));
        let mut closed = Vec::new();
        HttpResponse::json(200, "OK", "{}".to_owned())
            .write_to(&mut closed)
            .expect("written");
        assert!(String::from_utf8_lossy(&closed).contains("\r\nConnection: close\r\n\r\n{}"));
    }

    /// **Bytes read past a request are carried to the next, before the socket** (K7): a buffer
    /// that took two requests leaves the second's bytes, and a reader carrying them serves them
    /// first, then the socket. Mutation: drop the carry, or serve the socket first: the bytes differ.
    #[test]
    fn bytes_past_a_request_are_carried_to_the_next() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bound");
        let mut client =
            std::net::TcpStream::connect(listener.local_addr().expect("address")).expect("connect");
        let (mut server, _) = listener.accept().expect("accept");
        client
            .write_all(b"GET /a HTTP/1.1\r\n\r\nGET /b HTTP/1.1\r\n")
            .expect("written");
        std::thread::sleep(std::time::Duration::from_millis(50));
        let carry = {
            let mut reader = BufReader::new(DeadlineReader::new(&mut server, None));
            assert_eq!(
                HttpHead::read_from(&mut reader, &HttpLimits::strict())
                    .expect("a")
                    .target(),
                "/a"
            );
            leftover(reader)
        };
        assert_eq!(carry, b"GET /b HTTP/1.1\r\n");
        client.write_all(b"\r\n").expect("the rest");
        let mut reader =
            BufReader::new(DeadlineReader::new(&mut server, None).carrying(carry.clone()));
        assert_eq!(
            HttpHead::read_from(&mut reader, &HttpLimits::strict())
                .expect("b")
                .target(),
            "/b"
        );
        assert!(leftover(reader).is_empty(), "nothing past the second");
        let mut partial = DeadlineReader::new(&mut server, None).carrying(carry);
        let mut two = [0_u8; 2];
        partial.read_exact(&mut two).expect("two carried bytes");
        assert_eq!(&two, b"GE");
        let reader = BufReader::with_capacity(4, partial);
        assert_eq!(
            leftover(reader),
            b"T /b HTTP/1.1\r\n",
            "unserved carry is kept"
        );
    }
}

/// **A connection written under an absolute deadline per frame** (TF-P02-104, the write side of the
/// doorway check of 2026-11-04). The socket's own write timeout bounds one `send` that makes no
/// progress, so a client that reads a few bytes now and then (or a kernel whose buffers keep
/// growing) restarts it and one answer could hold the loop several times the bound, by an amount
/// that depends on the host's buffer sizes. Here a *frame* — everything written between two
/// flushes — has one deadline from its first write: [`crate::server::WRITE_STALL`] plus its bytes
/// at the task floor ([`crate::server::TASK_BODY_FLOOR_BYTES_PER_SECOND`]); a write past it fails
/// with `TimedOut` whatever the buffers did. A flush ends the frame.
pub struct BoundedWrite<S: std::borrow::BorrowMut<std::net::TcpStream>> {
    inner: S,
    /// When the current frame began and how many of its bytes are written.
    frame: Option<(std::time::Instant, u64)>,
}

impl<S: std::borrow::BorrowMut<std::net::TcpStream>> BoundedWrite<S> {
    /// Bounds the writes to `inner`.
    pub const fn new(inner: S) -> Self {
        Self { inner, frame: None }
    }

    /// Arms the socket for a write of `pending` more bytes of the frame, or fails with `TimedOut`
    /// when the frame's deadline has passed.
    fn arm(&mut self, pending: u64) -> std::io::Result<()> {
        let now = std::time::Instant::now();
        let (began, written) = *self.frame.get_or_insert((now, 0));
        let allowed = crate::server::WRITE_STALL
            + std::time::Duration::from_secs(
                written.saturating_add(pending) / crate::server::TASK_BODY_FLOOR_BYTES_PER_SECOND,
            );
        let left = began
            .checked_add(allowed)
            .and_then(|deadline| deadline.checked_duration_since(now))
            .filter(|left| !left.is_zero())
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::TimedOut))?;
        self.inner
            .borrow_mut()
            .set_write_timeout(Some(left.min(crate::server::WRITE_STALL)))
    }

    fn wrote(&mut self, n: usize) {
        if let Some((_, written)) = self.frame.as_mut() {
            *written = written.saturating_add(n as u64);
        }
    }
}

impl<S: std::borrow::BorrowMut<std::net::TcpStream>> Write for BoundedWrite<S> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.arm(bytes.len() as u64)?;
        let n = self.inner.borrow_mut().write(bytes)?;
        self.wrote(n);
        Ok(n)
    }

    fn write_vectored(&mut self, bufs: &[IoSlice<'_>]) -> std::io::Result<usize> {
        self.arm(bufs.iter().map(|buf| buf.len() as u64).sum())?;
        let n = self.inner.borrow_mut().write_vectored(bufs)?;
        self.wrote(n);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.frame = None;
        self.inner.borrow_mut().flush()
    }
}
