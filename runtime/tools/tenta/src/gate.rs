// =============================================================================
// File: gate.rs
// Description: `tenta gate --image` and `tenta gate --tensors`, the closed-loop clients of the
//              `tentaforge-tensor-graph-v1` profile (ADR-0003 tensor-graph amendment; TF-P02-080
//              S6 packet section 9 with the owner's task-level amendment of S6-2, 2026-10-12).
//              They measure the production path from the client's side: one request per
//              inference over loopback TCP to a running `tenta serve`, HTTP and the server's whole
//              entry inside the span. `--image` is the gated task: a JPEG upload to
//              `/v1/vision/detect`, from the file's bytes in this process's memory to the JSON
//              detections in its memory. `--tensors` (`/v1/tensors`) is diagnostic.
//              `--image` also holds its first answer to a reference answer for the same photograph
//              (TentaForge's CPU answer, the S6-0 goldens) under the S3-6 task metric with an
//              explicit NMS near-tie rule, and compares every warm-up answer too.
// Example: tenta --model yunet=yunet.onnx gate --image p05.jpg --reference p05.json
//              --bind 127.0.0.1:8080 --bearer-file bearer.txt
// =============================================================================

use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::time::{Duration, Instant};

/// The collection rules of a cell's closed loop. The profile's are [`PROFILE`] and are not flags;
/// the tests drive the same loop with a shorter one.
struct Profile {
    /// The warm-up: at least this many inferences …
    warmup_inferences: usize,
    /// … and at least this long, whichever ends later.
    warmup: Duration,
    /// Each of the `TRIAL_COUNT` trials: at least this many inferences …
    trial_inferences: usize,
    /// … and at least this long.
    trial: Duration,
    /// A cell counts at least this many inferences.
    counted_floor: usize,
}

/// `tentaforge-tensor-graph-v1`: warm-up max(50, 5 s), ten trials of max(100, 3 s), ≥ 1,000 counted.
const PROFILE: Profile = Profile {
    warmup_inferences: 50,
    warmup: Duration::from_secs(5),
    trial_inferences: 100,
    trial: Duration::from_secs(3),
    counted_floor: 1000,
};
/// Ten counted trials (Student's t below has nine degrees of freedom).
const TRIAL_COUNT: usize = 10;
/// The coefficient of variation of the ten trial p50s above which the cell is not a result.
const CV_BOUND: f64 = 0.03;
/// Student's t, two-sided 95 %, nine degrees of freedom (ten trials).
const T_975_DF9: f64 = 2.262_157_162_740_991_5;
/// The answer head must end within this many bytes; the server's head is far shorter.
const HEAD_LIMIT: usize = 4096;
/// The largest answer body this client allocates for: the bridge's payload cap (ADR-0012), far
/// above a YuNet answer frame (0.54 MB) or a detection answer (kilobytes). A larger
/// `Content-Length` is refused before any allocation.
const BODY_LIMIT: usize = (64 << 20) + 4096;
/// The whole of one exchange — connect, write the request, read the whole answer — must end
/// within this long. A CPU-server YuNet answer takes about half a second; a server that stops
/// answering, or trickles, ends the cell with an error instead of hanging it.
const EXCHANGE_TIMEOUT: Duration = Duration::from_secs(60);

/// S3-6 (ort-capture.md §4): a score in this closed range on either side is near the threshold;
/// the detection is named and removed from its side.
const NEAR_SCORE: (f64, f64) = (0.499, 0.501);
/// S3-6: every matched pair has at least this IoU …
const PAIR_IOU: f64 = 0.99;
/// … and each landmark lies within this fraction of the reference box's shorter side.
const LANDMARK_FRACTION: f64 = 0.01;
/// YuNet's NMS bound: a candidate is suppressed by a kept box it overlaps at IoU ≥ 0.3.
const NMS_IOU: f64 = 0.3;
/// S3-6 step 3 (ort-capture.md §4): a suppression decision whose IoU lies in this closed range is
/// near the NMS threshold; the lower-scored box of the pair is named and removed from both sides.
const NEAR_IOU: (f64, f64) = (0.299, 0.301);
/// **The score drift one detection may show between two conforming implementations on the same
/// input tensors** (PM review round 3, 2026-10-13), **provisional**: the S3-6 score error contract
/// (the S6 packet's C6, the propagated score bound near the 0.5 floor below 10⁻³), because no GPU
/// answer exists yet; S6-Z recalibrates it from the high quantiles of GPU-against-CPU score drift
/// on identical tensors. Gated on every matched pair (both answers come from TentaForge's own
/// decoded pixels) and on a near-tie's answer survivor against the candidate it stands for.
/// Observed on identical tensors (ORT CPU EP against TentaForge's CPU, 150 matched detections of
/// the 24 photographs): at most 4.3·10⁻⁷.
const SCORE_DRIFT: f64 = 1.0e-3;
/// **The reference's own gap in an NMS near-tie** (PM review round 3): the reference's survivor
/// may outscore the candidate it suppressed by at most this — implementation-independent, both
/// scores are the reference's. The S3-6 envelope, within which two scores are a coin toss between
/// runtimes; the one observed tie (p21) has a gap of 7·10⁻⁶. A drift of `SCORE_DRIFT` on each
/// score could cross gaps up to 2·10⁻³; the bound stays at the envelope, the stricter of the two.
const TIE_REFERENCE_GAP: f64 = 1.0e-3;
/// S3-6 step 3 admits at most this many near-threshold suppression decisions per photograph
/// (PM review round 4); each is named, and a photograph with more fails.
const MAX_NEAR_NMS: usize = 2;
/// How far the IoU of two reference candidates may sit outside `NEAR_IOU` and still admit an
/// answer-side decision: the replay runs on the candidates' binary32 image-pixel coordinates,
/// which round an IoU near 0.3 by a few 10⁻⁷ at the S6 photographs' box sizes.
const REPLAY_TOLERANCE: f64 = 1.0e-6;
/// `gate --cycle`: how many times the photograph list is cycled.
const CYCLES: usize = 4;
/// `gate --cycle`: the list names exactly the S6 gate's photographs, each once.
const CYCLE_PHOTOGRAPHS: usize = 24;
/// **The S6 gate's 24 photographs by SHA-256** (p01–p24, the S4 manifest's primary photographs,
/// `evidence/TF-P02-080/s4-onnx-processors-readiness-20261007/photos/photos.tsv`, equal to the
/// goldens' `jpeg_sha256`): a `--cycle` list names exactly these files (PM review round 4).
const GATE_PHOTOGRAPHS: [&str; CYCLE_PHOTOGRAPHS] = [
    "c78690938ae1d4f320faa2766f63c4b6c67291e0c11deb8b74ee476b70be5fe6",
    "20d2487df5bb63737833b094daca29918fd05f0f7f3cfc5e4d92cac25cf1df88",
    "91eb84af6bd67c97a961ce8b9cac90ea15700e37ea930c283188c1c986eef8a3",
    "aaea233b9059d011d2ef8567fa82cfaddf1a51e3ace73dd2807c68daec97dfb7",
    "27aabda3439db03f3cdad49cd456f86655c2ac1e5b76f22e07327b05fe269a32",
    "05992260d250a73b6a3a63be7a6797376c91f322939ff56a8c3c1ba54ca14887",
    "9e89bd73bb1280358a7fe29d0f3b32d48455f7d640c76c6dde5ca75917ce9a98",
    "e1b83c9fccb5a834e7c578c8b230a967deb9a9da631dc69661348e97bae80fd8",
    "94191e9cff1d7ca39fd17f98af0ad08f5826766490dd70a9cea0696a681e556e",
    "0791e341c13239c937163365e23b432b0d13dfc967314084791a0faa544a76ed",
    "b4db8931de10741875b3bae3e37a0db0ff511057fbda533c7decfb2338108ec7",
    "cc06b9ddedb053516518026f503ab852afca2f43a7bbee115acb0b0eb945611c",
    "988e4759a0b56eb36da78e5ae644578cba7edf2a4801f9d32aef24ad5d81d88a",
    "ba9ccc7c8accc044ebe71fbe402255d45f4cb0fec67f2c9afbfb4ed71d671784",
    "693fc3c4a0379b5de5f9a8ce2706356ce1c192aedbc9c4a67c13f479bf1c24ff",
    "4cfce6e8a55b18948523013c702496c208b5de07fb93470181c5910019d2fdf4",
    "229e248318491aea5524d1fa01ae9a4efedbc3e2743fec431b1e9d5512d2dc0f",
    "2f790b92fa316aa2c3c436811928c733ace00d3c5cc1090ef36ece4b81b38d68",
    "3167c5131e17ab0d67cf336b915ce4023460b97cfd6e05fb34dc0476dc1f6d25",
    "e694d016c4cfe599735c0457c9181b5963d7c2aa82a00bbf67b9dbde4106e3d1",
    "d9aff184e652e5692cfd5b7a24861617261c2a2608ec56ca86a3da477f5e4b23",
    "a7c5fff7308a655ad2df4248f449ac36e44b24cf0dbd5735fc14227a74cc736c",
    "31af68113716f940b34e857887196aaa51ba58f1fc517e39ecb1f839f756a6ac",
    "ce373ba2ba0dbc423fbb1398a359d5b74038ac9f656ac6c8f09221b0e37aa070",
];
/// A detection answer is a few nested arrays deep; the parser refuses anything deeper.
const JSON_DEPTH: usize = 16;

/// The multipart boundary of a detection upload; no JPEG byte sequence the server reads past the
/// file part's length can end it early, because the part ends at the last `CRLF--boundary`.
const BOUNDARY: &str = "tenta-gate-image-7c1e9a3f5b2d4e60";

/// One request's bytes, built once: the head and the body, written in one call per inference.
struct Request {
    bytes: Vec<u8>,
}

impl Request {
    /// A request saying `Connection: close`: one connection per request, the S6 protocol's
    /// default.
    #[cfg(test)]
    fn over(route: &str, media: &str, address: &str, bearer: &str, body: &[u8]) -> Self {
        Self::with_connection(route, media, address, bearer, body, false)
    }

    /// [`Self::over`], or with `keep_alive` without `Connection: close` (HTTP/1.1's persistence,
    /// keep-alive K11).
    fn with_connection(
        route: &str,
        media: &str,
        address: &str,
        bearer: &str,
        body: &[u8],
        keep_alive: bool,
    ) -> Self {
        let connection = if keep_alive {
            ""
        } else {
            "Connection: close\r\n"
        };
        let head = format!(
            "POST {route} HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {bearer}\r\n\
             Content-Type: {media}\r\nContent-Length: {}\r\n{connection}\r\n",
            body.len()
        );
        let mut bytes = Vec::with_capacity(head.len() + body.len());
        bytes.extend_from_slice(head.as_bytes());
        bytes.extend_from_slice(body);
        Self { bytes }
    }
}

/// The `/v1/vision/detect` form: the model name, then the file, as the task route reads them.
fn detection_form(model: &str, file: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(file.len() + 512);
    body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
    body.extend_from_slice(
        format!("Content-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n").as_bytes(),
    );
    body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"upload.jpg\"\r\n\
          Content-Type: image/jpeg\r\n\r\n",
    );
    body.extend_from_slice(file);
    body.extend_from_slice(format!("\r\n--{BOUNDARY}--\r\n").as_bytes());
    body
}

/// A detection answer with its two per-run fields removed: the request number and the four
/// `*_wall_us` timings (wire.rs: the only fields that differ between two runs of one image).
fn detection_without_run_fields(answer: &[u8]) -> io::Result<Vec<u8>> {
    let text = std::str::from_utf8(answer).map_err(|_| io::Error::other("a non-UTF-8 answer"))?;
    let request = text
        .find(",\"request\":")
        .ok_or_else(|| io::Error::other("a detection answer without its request number"))?;
    let after = text.get(request + 11..).unwrap_or_default();
    let end = after
        .find(',')
        .ok_or_else(|| io::Error::other("a truncated detection answer"))?;
    let timings = text
        .rfind(",\"timings\":{")
        .ok_or_else(|| io::Error::other("a detection answer without its timings"))?;
    if timings < request + 11 + end {
        return Err(io::Error::other(
            "a detection answer out of its fixed key order",
        ));
    }
    let mut kept = Vec::with_capacity(text.len());
    kept.extend_from_slice(text.get(..request).unwrap_or_default().as_bytes());
    kept.extend_from_slice(
        text.get(request + 11 + end..timings)
            .unwrap_or_default()
            .as_bytes(),
    );
    kept.push(b'}');
    Ok(kept)
}

/// The server's own request number in a detection answer (`"request":N`), for joining a span
/// with the server's log.
fn server_request(answer: &[u8]) -> Option<u64> {
    let text = std::str::from_utf8(answer).ok()?;
    let after = text.get(text.find(",\"request\":")? + 11..)?;
    after.get(..after.find(',')?)?.parse().ok()
}

/// A JSON value, as far as a detection answer needs one.
#[derive(Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

/// A strict, bounded JSON reader (RFC 8259 grammar, nesting at most `JSON_DEPTH`).
struct JsonReader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl JsonReader<'_> {
    fn parse(bytes: &[u8]) -> io::Result<Json> {
        let mut reader = JsonReader { bytes, at: 0 };
        let value = reader.value(0)?;
        reader.space();
        if reader.at != bytes.len() {
            return Err(reader.error("trailing bytes"));
        }
        Ok(value)
    }

    fn error(&self, what: &str) -> io::Error {
        io::Error::other(format!(
            "a malformed JSON answer at byte {}: {what}",
            self.at
        ))
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn word(&mut self, word: &[u8], value: Json) -> io::Result<Json> {
        if self.bytes.get(self.at..self.at + word.len()) == Some(word) {
            self.at += word.len();
            Ok(value)
        } else {
            Err(self.error("an unknown word"))
        }
    }

    fn value(&mut self, depth: usize) -> io::Result<Json> {
        if depth > JSON_DEPTH {
            return Err(self.error("nested too deeply"));
        }
        self.space();
        match self.peek() {
            Some(b'n') => self.word(b"null", Json::Null),
            Some(b't') => self.word(b"true", Json::Bool(true)),
            Some(b'f') => self.word(b"false", Json::Bool(false)),
            Some(b'"') => self.text().map(Json::Text),
            Some(b'[') => {
                self.at += 1;
                let mut items = Vec::new();
                self.space();
                if self.peek() == Some(b']') {
                    self.at += 1;
                    return Ok(Json::Array(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    self.space();
                    match self.peek() {
                        Some(b',') => self.at += 1,
                        Some(b']') => {
                            self.at += 1;
                            return Ok(Json::Array(items));
                        }
                        _ => return Err(self.error("an array without `,` or `]`")),
                    }
                }
            }
            Some(b'{') => {
                self.at += 1;
                let mut members = Vec::new();
                self.space();
                if self.peek() == Some(b'}') {
                    self.at += 1;
                    return Ok(Json::Object(members));
                }
                loop {
                    self.space();
                    if self.peek() != Some(b'"') {
                        return Err(self.error("an object key that is not a string"));
                    }
                    let key = self.text()?;
                    self.space();
                    if self.peek() != Some(b':') {
                        return Err(self.error("an object member without `:`"));
                    }
                    self.at += 1;
                    members.push((key, self.value(depth + 1)?));
                    self.space();
                    match self.peek() {
                        Some(b',') => self.at += 1,
                        Some(b'}') => {
                            self.at += 1;
                            return Ok(Json::Object(members));
                        }
                        _ => return Err(self.error("an object without `,` or `}`")),
                    }
                }
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(self.error("no value")),
        }
    }

    fn number(&mut self) -> io::Result<Json> {
        let start = self.at;
        let digits = |reader: &mut Self| {
            let from = reader.at;
            while matches!(reader.peek(), Some(b'0'..=b'9')) {
                reader.at += 1;
            }
            reader.at > from
        };
        if self.peek() == Some(b'-') {
            self.at += 1;
        }
        if self.peek() == Some(b'0') {
            self.at += 1;
        } else if !digits(self) {
            return Err(self.error("a number without digits"));
        }
        if self.peek() == Some(b'.') {
            self.at += 1;
            if !digits(self) {
                return Err(self.error("a fraction without digits"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.at += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.at += 1;
            }
            if !digits(self) {
                return Err(self.error("an exponent without digits"));
            }
        }
        std::str::from_utf8(self.bytes.get(start..self.at).unwrap_or_default())
            .ok()
            .and_then(|text| text.parse::<f64>().ok())
            .filter(|value| value.is_finite())
            .map(Json::Number)
            .ok_or_else(|| self.error("a number out of range"))
    }

    fn text(&mut self) -> io::Result<String> {
        self.at += 1;
        let mut out = Vec::new();
        loop {
            let byte = self
                .peek()
                .ok_or_else(|| self.error("an unterminated string"))?;
            self.at += 1;
            match byte {
                b'"' => break,
                b'\\' => {
                    let escaped = self.peek().ok_or_else(|| self.error("a cut escape"))?;
                    self.at += 1;
                    let plain = match escaped {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let code = self
                                .bytes
                                .get(self.at..self.at + 4)
                                .and_then(|h| std::str::from_utf8(h).ok())
                                .and_then(|h| u32::from_str_radix(h, 16).ok())
                                .ok_or_else(|| self.error("a bad \\u escape"))?;
                            self.at += 4;
                            char::from_u32(code).unwrap_or('\u{fffd}')
                        }
                        _ => return Err(self.error("an unknown escape")),
                    };
                    let mut buffer = [0_u8; 4];
                    out.extend_from_slice(plain.encode_utf8(&mut buffer).as_bytes());
                }
                0..=0x1f => return Err(self.error("a control byte in a string")),
                _ => out.push(byte),
            }
        }
        String::from_utf8(out).map_err(|_| self.error("a string that is not UTF-8"))
    }
}

fn member<'a>(object: &'a Json, key: &str) -> Option<&'a Json> {
    match object {
        Json::Object(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

fn numbers<const N: usize>(value: &Json) -> Option<[f64; N]> {
    let Json::Array(items) = value else {
        return None;
    };
    let mut out = [0.0; N];
    if items.len() != N {
        return None;
    }
    for (slot, item) in out.iter_mut().zip(items) {
        let Json::Number(number) = item else {
            return None;
        };
        *slot = *number;
    }
    Some(out)
}

/// One detection of an answer: its score, box `(x1, y1, x2, y2)` and landmarks (`None` absent).
#[derive(Clone, Debug, PartialEq)]
struct Found {
    score: f64,
    bbox: [f64; 4],
    landmarks: Vec<Option<[f64; 2]>>,
}

/// A list of detections (`score`, `box`, `landmarks`), in its order.
fn found_list(list: Option<&Json>) -> io::Result<Vec<Found>> {
    let bad = || io::Error::other("an answer whose detections are not score, box and landmarks");
    let Some(Json::Array(list)) = list else {
        return Err(bad());
    };
    list.iter()
        .map(|item| {
            let Some(Json::Number(score)) = member(item, "score") else {
                return Err(bad());
            };
            let bbox = member(item, "box").and_then(numbers::<4>).ok_or_else(bad)?;
            let landmarks = match member(item, "landmarks") {
                None => Vec::new(),
                Some(Json::Array(points)) => points
                    .iter()
                    .map(|point| match point {
                        Json::Null => Ok(None),
                        point => numbers::<2>(point).map(Some).ok_or_else(bad),
                    })
                    .collect::<io::Result<_>>()?,
                Some(_) => return Err(bad()),
            };
            Ok(Found {
                score: *score,
                bbox,
                landmarks,
            })
        })
        .collect()
}

/// The detections of a `vision.detection` answer, in answer order.
fn detections(answer: &[u8]) -> io::Result<Vec<Found>> {
    found_list(member(&JsonReader::parse(answer)?, "detections"))
}

/// **A reference answer** (the S6-0 goldens, `tools/s6_task_goldens.py`): TentaForge's CPU answer
/// for one photograph, the photograph's SHA-256 and TentaForge's pre-NMS candidates for it, mapped
/// to image pixels as the answer's detections are.
#[derive(Debug)]
struct Reference {
    detections: Vec<Found>,
    candidates: Vec<Found>,
    jpeg_sha256: [u8; 32],
}

impl Reference {
    fn read(bytes: &[u8]) -> io::Result<Self> {
        let json = JsonReader::parse(bytes)?;
        let Some(Json::Text(hex)) = member(&json, "jpeg_sha256") else {
            return Err(io::Error::other(
                "a reference answer without the photograph's jpeg_sha256",
            ));
        };
        let mut jpeg_sha256 = [0_u8; 32];
        let digits = hex.as_bytes();
        if digits.len() != 64 {
            return Err(io::Error::other("a jpeg_sha256 that is not 64 hex digits"));
        }
        for (slot, pair) in jpeg_sha256.iter_mut().zip(digits.as_chunks::<2>().0.iter()) {
            *slot = std::str::from_utf8(pair)
                .ok()
                .and_then(|pair| u8::from_str_radix(pair, 16).ok())
                .ok_or_else(|| io::Error::other("a jpeg_sha256 that is not 64 hex digits"))?;
        }
        let reference = Self {
            detections: found_list(member(&json, "detections"))?,
            candidates: found_list(member(&json, "candidates"))?,
            jpeg_sha256,
        };
        if !reproduces(&nms_replay(&reference.candidates).0, &reference.detections) {
            return Err(io::Error::other(
                "a reference whose candidates, through NMS, do not give its detections",
            ));
        }
        Ok(reference)
    }

    /// Refuses a reference that belongs to another photograph.
    fn belongs_to(&self, file: &[u8], path: &Path) -> io::Result<()> {
        if sha256(file) == self.jpeg_sha256 {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "the reference answer belongs to another photograph than {}",
                    path.display()
                ),
            ))
        }
    }
}

/// SHA-256 (FIPS 180-4), for the reference's photograph identity only: this binary has no direct
/// edge to a hashing crate (`E139`), and the identity check is not a security boundary.
fn sha256(message: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut tail = Vec::with_capacity(128);
    let whole = message.len() / 64 * 64;
    tail.extend_from_slice(message.get(whole..).unwrap_or_default());
    tail.push(0x80);
    while tail.len() % 64 != 56 {
        tail.push(0);
    }
    tail.extend_from_slice(&((message.len() as u64).wrapping_mul(8)).to_be_bytes());
    let blocks = message
        .get(..whole)
        .unwrap_or_default()
        .as_chunks::<64>()
        .0
        .iter()
        .chain(tail.as_chunks::<64>().0.iter());
    for block in blocks {
        let mut w = [0_u32; 64];
        for (word, bytes) in w.iter_mut().zip(block.as_chunks::<4>().0.iter()) {
            *word = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16]
                .wrapping_add(s0)
                .wrapping_add(w[t - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for t in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choose = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(choose)
                .wrapping_add(K[t])
                .wrapping_add(w[t]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(value);
        }
    }
    let mut digest = [0_u8; 32];
    for (bytes, word) in digest.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        bytes.copy_from_slice(&word.to_be_bytes());
    }
    digest
}

fn box_iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let width = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let height = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = width * height;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// The largest landmark distance over the reference box's shorter side (Euclidean); infinite
/// when one side lacks a landmark the other has.
fn landmark_ratio(reference: &Found, other: &Found) -> f64 {
    let [x1, y1, x2, y2] = reference.bbox;
    let short = (x2 - x1).min(y2 - y1);
    let mut worst = 0.0_f64;
    if reference.landmarks.len() != other.landmarks.len() {
        return f64::INFINITY;
    }
    for (p, q) in reference.landmarks.iter().zip(&other.landmarks) {
        match (p, q) {
            (None, None) => {}
            (Some(p), Some(q)) => {
                let distance = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
                worst = worst.max(if short > 0.0 {
                    distance / short
                } else {
                    f64::INFINITY
                });
            }
            _ => return f64::INFINITY,
        }
    }
    worst
}

/// One matched pair outside the gate: the reference score, the other score, their IoU and the
/// landmark ratio.
type Pair = (f64, f64, f64, f64);

/// One near-threshold suppression decision (S3-6 step 3): which side made it, the kept box's
/// score, the dropped (lower-scored) box's score, their IoU, how many dependents left with it,
/// and how many detections it removed from the reference and from the answer.
type NearDecision = (&'static str, f64, f64, f64, usize, usize, usize);

/// The S3-6 comparison of two final answers (s6_task_compare.py implements the same rule).
#[derive(Debug, Default, PartialEq)]
struct Comparison {
    /// The answer could not be read as detections: a failure, never a pass.
    unreadable: bool,
    /// NMS replayed over the reference's candidates does not give its detections: the reference
    /// cannot ground the rule, a failure, never a pass.
    unreproduced: bool,
    counts: (usize, usize),
    near_threshold: Vec<f64>,
    near_nms: Vec<NearDecision>,
    /// Near-threshold pairs of the answer's own that no pair of reference candidates stands for:
    /// named, never dropped.
    unadmitted_near_nms: Vec<(f64, f64, f64)>,
    /// More than `MAX_NEAR_NMS` step-3 decisions: their number, a failure.
    too_many_near_nms: usize,
    ties: Vec<Pair>,
    failures: Vec<Pair>,
    worst_iou: f64,
    worst_landmark: f64,
    worst_score_drift: f64,
}

impl Comparison {
    fn passes(&self) -> bool {
        !self.unreadable
            && !self.unreproduced
            && self.too_many_near_nms == 0
            && self.counts.0 == self.counts.1
            && self.failures.is_empty()
    }

    fn describe(&self) -> String {
        use std::fmt::Write as _;
        if self.unreadable {
            return "FAIL unreadable-answer".to_owned();
        }
        if self.unreproduced {
            return "FAIL reference-candidates-do-not-reproduce-its-detections".to_owned();
        }
        let mut text = format!(
            "{} detections={}/{} min_iou={:.6} max_landmark_over_short_side={:.2e} \
             max_score_drift={:.2e}",
            if self.passes() { "pass" } else { "FAIL" },
            self.counts.0,
            self.counts.1,
            self.worst_iou,
            self.worst_landmark,
            self.worst_score_drift
        );
        for score in &self.near_threshold {
            let _ = write!(text, " near_threshold_named={score:.6}");
        }
        if !self.near_nms.is_empty() || self.too_many_near_nms > 0 {
            let _ = write!(
                text,
                " near_nms_decisions={}",
                self.too_many_near_nms.max(self.near_nms.len())
            );
        }
        if self.too_many_near_nms > 0 {
            let _ = write!(
                text,
                " failed_too_many_near_nms({}>{MAX_NEAR_NMS})",
                self.too_many_near_nms
            );
        }
        for (side, kept, dropped, iou, dependents, from_reference, from_answer) in &self.near_nms {
            let _ = write!(
                text,
                " near_nms_named({side},kept={kept:.6},dropped={dropped:.6},iou={iou:.4},\
                 dependents={dependents},removed={from_reference}/{from_answer})"
            );
        }
        for (kept, other, iou) in &self.unadmitted_near_nms {
            let _ = write!(
                text,
                " near_nms_not_admitted(answer,kept={kept:.6},other={other:.6},iou={iou:.4})"
            );
        }
        for (label, pairs) in [
            ("nms_near_tie", &self.ties),
            ("failed_pair", &self.failures),
        ] {
            for (a, b, iou, landmark) in pairs {
                let _ = write!(
                    text,
                    " {label}(reference={a:.6},answer={b:.6},iou={iou:.4},landmark={landmark:.3})"
                );
            }
        }
        text
    }
}

/// Both S3-6 geometry conditions on one pair: IoU ≥ 0.99 and every landmark within 0.01 × the
/// shorter side of `reference`'s box.
fn matches(reference: &Found, other: &Found) -> bool {
    box_iou(&reference.bbox, &other.bbox) >= PAIR_IOU
        && landmark_ratio(reference, other) <= LANDMARK_FRACTION
}

fn near_iou(iou: f64) -> bool {
    (NEAR_IOU.0..=NEAR_IOU.1).contains(&iou)
}

/// **NMS replayed over the reference's pre-NMS candidates** as yunet-v1 runs it: a stable
/// descending score order, each candidate suppressed by the first kept box it overlaps at
/// IoU ≥ 0.3. Returns the kept candidates and every decision `(kept, other, IoU)` whose IoU lies
/// in `NEAR_IOU` (S3-6 step 3).
fn nms_replay(candidates: &[Found]) -> (Vec<&Found>, Vec<(&Found, &Found, f64)>) {
    let mut order: Vec<&Found> = candidates.iter().collect();
    order.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<&Found> = Vec::new();
    let mut decisions = Vec::new();
    for c in order {
        let mut suppressed = false;
        for k in &kept {
            let iou = box_iou(&k.bbox, &c.bbox);
            if near_iou(iou) {
                decisions.push((*k, c, iou));
            }
            if iou >= NMS_IOU {
                suppressed = true;
                break;
            }
        }
        if !suppressed {
            kept.push(c);
        }
    }
    (kept, decisions)
}

/// `low` and every reference candidate whose survival may hang on it: transitively, each
/// candidate of no higher score that `low` (or a dependent) overlaps at IoU ≥ 0.299 (the window's
/// low end), which one side may have suppressed and the other kept once `low` is decided
/// differently (PM review round 4).
fn dependents<'a>(low: &'a Found, candidates: &'a [Found]) -> Vec<&'a Found> {
    let mut gone = vec![low];
    let mut frontier = vec![low];
    while let Some(x) = frontier.pop() {
        for c in candidates {
            if c.score <= x.score
                && box_iou(&x.bbox, &c.bbox) >= NEAR_IOU.0
                && !gone
                    .iter()
                    .any(|g| std::ptr::eq(*g, c) || (g.score == c.score && g.bbox == c.bbox))
            {
                gone.push(c);
                frontier.push(c);
            }
        }
    }
    gone
}

/// A detection as the binary32 values it spells (the answer's values are binary32; two decimal
/// spellings of one binary32 value are the same value).
fn binary32_key(d: &Found) -> Vec<u32> {
    let mut key = vec![(d.score as f32).to_bits()];
    key.extend(d.bbox.iter().map(|v| (*v as f32).to_bits()));
    for point in &d.landmarks {
        match point {
            Some([x, y]) => key.extend([1, (*x as f32).to_bits(), (*y as f32).to_bits()]),
            None => key.push(0),
        }
    }
    key
}

/// The replay's survivors are the reference's detections, binary32 value for value.
fn reproduces(kept: &[&Found], detections: &[Found]) -> bool {
    let mut a: Vec<Vec<u32>> = kept.iter().map(|d| binary32_key(d)).collect();
    let mut b: Vec<Vec<u32>> = detections.iter().map(binary32_key).collect();
    a.sort();
    b.sort();
    a == b
}

/// **The NMS near-tie condition for one failing pair** (PM reviews rounds 2 and 3): the answer's
/// survivor `other` is one of the reference's pre-NMS candidates `c` (it matches `c` under both
/// geometry conditions) that `survivor` suppressed (IoU ≥ 0.3, `survivor`'s score ≥ `c`'s; in a
/// genuine NMS result no other survivor overlaps `survivor` that much, so `c` was suppressed),
/// the reference's own gap `survivor − c` is at most `TIE_REFERENCE_GAP`, and `other`'s score is
/// `c`'s up to `SCORE_DRIFT`.
fn near_tie(survivor: &Found, other: &Found, reference: &Reference) -> bool {
    reference.candidates.iter().any(|c| {
        matches(c, other)
            && box_iou(&survivor.bbox, &c.bbox) >= NMS_IOU
            && (0.0..=TIE_REFERENCE_GAP).contains(&(survivor.score - c.score))
            && (other.score - c.score).abs() <= SCORE_DRIFT
    })
}

/// **The S3-6 task metric on two final answers from the same input tensors** (ort-capture.md §4
/// as it applies after NMS; `tools/s6_task_compare.py` implements the same rule):
///
/// 1. near-threshold detections (score in `[0.499, 0.501]`) are named and removed from their side;
/// 2. near-threshold suppression decisions (S3-6 step 3): NMS is replayed over the reference's
///    candidates (it must give the reference's detections, or nothing passes), and every
///    decision with IoU in `[0.299, 0.301]` is named, as is every pair of the answer's detections
///    with IoU there (a decision the answer made not to suppress); the lower-scored box of each
///    pair leaves both sides (the reference detection that is it, every answer detection
///    matching it);
/// 3. the counts must agree; greedy matching in descending reference score gives each reference
///    detection the remaining detection of greatest IoU;
/// 4. a pair passes with IoU ≥ 0.99, every landmark within 0.01 × the reference box's shorter
///    side (a landmark count or presence that differs fails) and a score drift of at most
///    `SCORE_DRIFT`;
/// 5. a pair failing the geometry is a named NMS near-tie, and passes, only under [`near_tie`]
///    and only once per photograph.
fn compare(reference: &Reference, other: &[Found]) -> Comparison {
    let (kept, decisions) = nms_replay(&reference.candidates);
    if !reproduces(&kept, &reference.detections) {
        return Comparison {
            unreproduced: true,
            ..Comparison::default()
        };
    }
    let near = |d: &&Found| (NEAR_SCORE.0..=NEAR_SCORE.1).contains(&d.score);
    let mut result = Comparison {
        near_threshold: reference
            .detections
            .iter()
            .chain(other)
            .filter(near)
            .map(|d| d.score)
            .collect(),
        worst_iou: 1.0,
        ..Comparison::default()
    };
    let mut ours: Vec<&Found> = reference.detections.iter().filter(|d| !near(d)).collect();
    let mut left: Vec<&Found> = other.iter().filter(|d| !near(d)).collect();
    let mut dropped: Vec<(&'static str, f64, &Found, f64)> = decisions
        .iter()
        .map(|(k, c, iou)| ("reference", k.score, *c, *iou))
        .collect();
    for (at, x) in left.iter().enumerate() {
        for y in left.iter().skip(at + 1) {
            let iou = box_iou(&x.bbox, &y.bbox);
            if !near_iou(iou) {
                continue;
            }
            let (high, low) = if x.score >= y.score { (x, y) } else { (y, x) };
            // Admitted only for boxes the reference itself had: candidates matching both whose
            // own IoU lies in the window too (round 4: a fabricated box matches no candidate).
            let pair = reference.candidates.iter().find_map(|ch| {
                if !matches(ch, high) {
                    return None;
                }
                reference.candidates.iter().find(|cl| {
                    !std::ptr::eq(*cl, ch)
                        && matches(cl, low)
                        && (NEAR_IOU.0 - REPLAY_TOLERANCE..=NEAR_IOU.1 + REPLAY_TOLERANCE)
                            .contains(&box_iou(&ch.bbox, &cl.bbox))
                })
            });
            match pair {
                None => result
                    .unadmitted_near_nms
                    .push((high.score, low.score, iou)),
                Some(cl) => {
                    if !dropped.iter().any(|d| std::ptr::eq(d.2, cl)) {
                        dropped.push(("answer", high.score, cl, iou));
                    }
                }
            }
        }
    }
    if dropped.len() > MAX_NEAR_NMS {
        result.too_many_near_nms = dropped.len();
        result.counts = (ours.len(), left.len());
        return result;
    }
    for (side, kept_score, low, iou) in dropped {
        let closure = dependents(low, &reference.candidates);
        let gone = |d: &&Found| {
            closure
                .iter()
                .any(|g| std::ptr::eq(*d, *g) || matches(g, d))
        };
        let (from_reference, from_answer) = (
            ours.iter().filter(|d| gone(d)).count(),
            left.iter().filter(|d| gone(d)).count(),
        );
        ours.retain(|d| !gone(d));
        left.retain(|d| !gone(d));
        result.near_nms.push((
            side,
            kept_score,
            low.score,
            iou,
            closure.len() - 1,
            from_reference,
            from_answer,
        ));
    }
    result.counts = (ours.len(), left.len());
    if ours.len() != left.len() {
        return result;
    }
    ours.sort_by(|a, b| b.score.total_cmp(&a.score));
    left.sort_by(|a, b| b.score.total_cmp(&a.score));
    for d in ours {
        let mut best = 0;
        let mut best_iou = f64::NEG_INFINITY;
        for (at, e) in left.iter().enumerate() {
            let iou = box_iou(&d.bbox, &e.bbox);
            if iou > best_iou {
                best = at;
                best_iou = iou;
            }
        }
        let e = left.remove(best);
        let ratio = landmark_ratio(d, e);
        let drift = (d.score - e.score).abs();
        if best_iou >= PAIR_IOU && ratio <= LANDMARK_FRACTION {
            if drift <= SCORE_DRIFT {
                result.worst_iou = result.worst_iou.min(best_iou);
                result.worst_landmark = result.worst_landmark.max(ratio);
                result.worst_score_drift = result.worst_score_drift.max(drift);
            } else {
                result.failures.push((d.score, e.score, best_iou, ratio));
            }
        } else if result.ties.is_empty() && near_tie(d, e, reference) {
            result.ties.push((d.score, e.score, best_iou, ratio));
        } else {
            result.failures.push((d.score, e.score, best_iou, ratio));
        }
    }
    result
}

/// An answer this client could not read counts as failing the reference.
fn checked(reference: &Reference, kept: &[u8]) -> Comparison {
    match detections(kept) {
        Ok(found) => compare(reference, &found),
        Err(_) => Comparison {
            unreadable: true,
            ..Comparison::default()
        },
    }
}

/// What one inference answered, read into buffers this client owns across the cell.
struct Answer {
    head: Vec<u8>,
    body: Vec<u8>,
}

impl Answer {
    fn with_capacity(body: usize) -> Self {
        Self {
            head: Vec::with_capacity(HEAD_LIMIT),
            body: Vec::with_capacity(body),
        }
    }
}

/// What is left of one exchange's whole deadline; a timed-out error once nothing is.
fn remaining(deadline: Instant) -> io::Result<Duration> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "the exchange did not end within its deadline",
        ))
    } else {
        Ok(left)
    }
}

/// The end of an answer head: the offset just past `CRLF CRLF`, which must lie within the first
/// `HEAD_LIMIT` bytes. `Ok(None)` while fewer than `HEAD_LIMIT` bytes are in and none ended it.
fn head_end(head: &[u8]) -> io::Result<Option<usize>> {
    let window = head.get(..head.len().min(HEAD_LIMIT)).unwrap_or_default();
    if let Some(end) = window.windows(4).position(|w| w == b"\r\n\r\n") {
        return Ok(Some(end + 4));
    }
    if head.len() >= HEAD_LIMIT {
        return Err(io::Error::other(format!(
            "the answer head does not end within {HEAD_LIMIT} bytes"
        )));
    }
    Ok(None)
}

/// **A gate client's connections** (keep-alive K11): one per request (`keep_alive` off, the S6
/// protocol's default), or one kept for the next request while the server keeps it.
struct Client<'a> {
    address: &'a str,
    keep_alive: bool,
    /// The connection the last answer left open.
    kept: Option<TcpStream>,
    /// Connections opened.
    connections: usize,
    /// Requests sent again on a new connection because a kept one was found closed before any
    /// answer byte (an idle close by the server).
    resent: usize,
}

impl<'a> Client<'a> {
    const fn new(address: &'a str, keep_alive: bool) -> Self {
        Self {
            address,
            keep_alive,
            kept: None,
            connections: 0,
            resent: 0,
        }
    }

    /// `connection=` of a cell's start line.
    const fn mode(&self) -> &'static str {
        if self.keep_alive {
            "keep-alive"
        } else {
            "per-request"
        }
    }

    /// **Sends one request and reads its whole answer: the timed span of one inference.** The
    /// whole exchange — connect (when no connection is kept), write, every read — ends by `limit`
    /// after it starts: each socket call is given only what is left of that one deadline, so a
    /// server that trickles cannot stretch it. A kept connection the server closed before any
    /// answer byte is replaced by a new one and the request sent once more, within the same
    /// deadline (its span then includes the connect).
    fn exchange(
        &mut self,
        request: &Request,
        media: &str,
        answer: &mut Answer,
        limit: Duration,
    ) -> io::Result<Duration> {
        let started = Instant::now();
        let deadline = started + limit;
        if let Some(stream) = self.kept.take() {
            match send_and_read(stream, request, media, answer, deadline)? {
                Sent::Answered(open) => {
                    self.kept = open;
                    return Ok(started.elapsed());
                }
                Sent::ClosedBeforeAnswer => self.resent += 1,
            }
        }
        let target = self.address.to_socket_addrs()?.next().ok_or_else(|| {
            io::Error::other(format!("`{}` names no socket address", self.address))
        })?;
        let stream = TcpStream::connect_timeout(&target, remaining(deadline)?)?;
        stream.set_nodelay(true)?;
        self.connections += 1;
        match send_and_read(stream, request, media, answer, deadline)? {
            Sent::Answered(open) => {
                self.kept = open.filter(|_| self.keep_alive);
                Ok(started.elapsed())
            }
            Sent::ClosedBeforeAnswer => Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the server closed before its answer head ended",
            )),
        }
    }
}

/// [`Client::exchange`] on a connection of its own: one request, one connection.
#[cfg(test)]
fn exchange(
    address: &str,
    request: &Request,
    media: &str,
    answer: &mut Answer,
    limit: Duration,
) -> io::Result<Duration> {
    Client::new(address, false).exchange(request, media, answer, limit)
}

/// What one send on a connection came to.
enum Sent {
    /// The whole answer, and the connection when the server keeps it open.
    Answered(Option<TcpStream>),
    /// The connection ended (closed or reset) before any answer byte.
    ClosedBeforeAnswer,
}

/// Writes `request` and reads its whole answer on `stream`, every call under `deadline`.
fn send_and_read(
    mut stream: TcpStream,
    request: &Request,
    media: &str,
    answer: &mut Answer,
    deadline: Instant,
) -> io::Result<Sent> {
    let mut written = 0;
    while written < request.bytes.len() {
        stream.set_write_timeout(Some(remaining(deadline)?))?;
        match stream.write(request.bytes.get(written..).unwrap_or_default()) {
            Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero)),
            Ok(n) => written += n,
            Err(error) if ended(&error) => return Ok(Sent::ClosedBeforeAnswer),
            Err(error) => return Err(error),
        }
    }
    answer.head.clear();
    answer.body.clear();
    let mut chunk = [0_u8; 16 * 1024];
    let body_at = loop {
        stream.set_read_timeout(Some(remaining(deadline)?))?;
        let read = match stream.read(&mut chunk) {
            Ok(read) => read,
            Err(error) if ended(&error) && answer.head.is_empty() => {
                return Ok(Sent::ClosedBeforeAnswer);
            }
            Err(error) => return Err(error),
        };
        if read == 0 {
            if answer.head.is_empty() {
                return Ok(Sent::ClosedBeforeAnswer);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the server closed before its answer head ended",
            ));
        }
        answer
            .head
            .extend_from_slice(chunk.get(..read).unwrap_or_default());
        if let Some(end) = head_end(&answer.head)? {
            break end;
        }
    };
    let length = content_length(answer.head.get(..body_at).unwrap_or_default(), media)?;
    if length > BODY_LIMIT {
        return Err(io::Error::other(format!(
            "the answer's Content-Length {length} exceeds {BODY_LIMIT} bytes"
        )));
    }
    answer
        .body
        .extend_from_slice(answer.head.get(body_at..).unwrap_or_default());
    answer.head.truncate(body_at);
    if answer.body.len() > length {
        return Err(io::Error::other(
            "the answer is longer than its Content-Length",
        ));
    }
    let mut filled = answer.body.len();
    answer.body.resize(length, 0);
    while filled < length {
        stream.set_read_timeout(Some(remaining(deadline)?))?;
        match stream.read(answer.body.get_mut(filled..).unwrap_or_default())? {
            0 => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "the server closed before its answer body ended",
                ));
            }
            n => filled += n,
        }
    }
    Ok(Sent::Answered((!closes(&answer.head)).then_some(stream)))
}

/// A connection the peer closed or reset.
fn ended(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::ConnectionReset
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::ConnectionAborted
    )
}

/// Whether an answer head ends its connection: `Connection: close` (every answer of a server
/// without keep-alive).
fn closes(head: &[u8]) -> bool {
    std::str::from_utf8(head).map_or(true, |text| {
        text.split("\r\n").any(|line| {
            line.split_once(':').is_some_and(|(name, value)| {
                name.eq_ignore_ascii_case("connection")
                    && value
                        .split(',')
                        .any(|token| token.trim().eq_ignore_ascii_case("close"))
            })
        })
    })
}

fn content_length(head: &[u8], expected: &str) -> io::Result<usize> {
    let text =
        std::str::from_utf8(head).map_err(|_| io::Error::other("a non-UTF-8 answer head"))?;
    let mut lines = text.split("\r\n");
    let status = lines.next().unwrap_or_default();
    if !status.starts_with("HTTP/1.1 200 ") {
        return Err(io::Error::other(format!("the server answered `{status}`")));
    }
    let mut length = None;
    let mut media = None;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse::<usize>().ok();
            } else if name.eq_ignore_ascii_case("content-type") {
                media = Some(value.trim());
            }
        }
    }
    if !media.is_some_and(|media| media.split(';').next().map(str::trim) == Some(expected)) {
        return Err(io::Error::other(format!(
            "the answer's media type is {media:?}, not {expected}"
        )));
    }
    length.ok_or_else(|| io::Error::other("the answer has no Content-Length"))
}

/// The model a `TFTRFRM1` frame names (ADR-0047 §1: magic, version 1, reserved 0, name length,
/// name). The server's codec admits the whole request frame; this client reads only the prefix,
/// and holds every counted answer to the first one byte for byte.
fn frame_model(frame: &[u8]) -> io::Result<&str> {
    let word = |at: usize| {
        frame
            .get(at..at + 4)
            .and_then(|b| b.try_into().ok())
            .map(u32::from_le_bytes)
    };
    if frame.get(..8) != Some(b"TFTRFRM1".as_slice()) || word(8) != Some(1) || word(12) != Some(0) {
        return Err(io::Error::other("not a version-1 tensor frame"));
    }
    let length = word(16).ok_or_else(|| io::Error::other("a truncated frame prefix"))? as usize;
    frame
        .get(20..20 + length)
        .and_then(|name| std::str::from_utf8(name).ok())
        .ok_or_else(|| io::Error::other("a frame whose model name is not UTF-8 within the frame"))
}

/// The nearest-rank percentile of sorted spans.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    let at = ((q * sorted.len() as f64) as usize).min(sorted.len().saturating_sub(1));
    sorted.get(at).copied().unwrap_or(f64::NAN)
}

fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    match n {
        0 => f64::NAN,
        _ if n % 2 == 1 => sorted[n / 2],
        _ => (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0,
    }
}

/// The cell's reduction: the mean of the ten trial p50s, Student's 95 % half width and the CV.
#[derive(Debug, PartialEq)]
struct Reduction {
    mean: f64,
    half_width: f64,
    cv: f64,
}

fn reduce(p50s: &[f64]) -> Reduction {
    let n = p50s.len() as f64;
    let mean = p50s.iter().sum::<f64>() / n;
    let deviation = (p50s.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0)).sqrt();
    Reduction {
        mean,
        half_width: T_975_DF9 * deviation / n.sqrt(),
        cv: deviation / mean,
    }
}

/// What one gate measures: its route, the request's and the answer's media types, how an answer
/// is admitted and what of it must agree from run to run, and the reference answer it is held to.
struct Cell<'a> {
    /// The collection rules: [`PROFILE`] for every command, a shorter one in the tests.
    profile: &'a Profile,
    kind: &'static str,
    route: &'static str,
    request_media: String,
    answer_media: &'static str,
    admit: &'a dyn Fn(&[u8]) -> io::Result<Vec<u8>>,
    /// `--image`: the reference answer; the first counted answer and every warm-up answer are
    /// compared with it under the S3-6 rule, and any of them failing fails the cell.
    reference: Option<&'a Reference>,
}

/// **`tenta gate --tensors <frame> --bind <address> --bearer-file <file>`** (diagnostic).
///
/// The frame's prefix must name the declared model; the model file is never opened here (the
/// evidence records its and the frame's hashes). Every counted answer must equal the first
/// answer after the warm-up byte for byte. Each inference's span is printed with this client's
/// sequence number; it equals the server's own `request=` number (so the server's `run_wall_us`
/// of the same request can be set beside it, S6-C25) only when this client is the first and only
/// client of a freshly started server.
pub(crate) fn tensor_cell(
    model_name: &str,
    model_path: &Path,
    frame_path: &Path,
    address: &str,
    bearer_path: &Path,
    keep_alive: bool,
) -> io::Result<()> {
    let frame = std::fs::read(frame_path)?;
    let named = frame_model(&frame)?;
    if named != model_name {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("the frame names model `{named}` and the declared model is `{model_name}`"),
        ));
    }
    let admit = |body: &[u8]| -> io::Result<Vec<u8>> {
        if frame_model(body)? != model_name {
            return Err(io::Error::other("the answer frame names another model"));
        }
        Ok(body.to_vec())
    };
    outcome(closed_loop(
        &Cell {
            profile: &PROFILE,
            kind: "tensors",
            route: "/v1/tensors",
            request_media: tenta_serving::server::TENSOR_FRAME_MEDIA_TYPE.to_owned(),
            answer_media: tenta_serving::server::TENSOR_FRAME_MEDIA_TYPE,
            admit: &admit,
            reference: None,
        },
        model_name,
        model_path,
        frame_path,
        &frame,
        &mut Client::new(address, keep_alive),
        bearer_path,
    )?)
}

/// **`tenta gate --image <jpeg> --reference <answer> --bind <address> --bearer-file <file>`**:
/// the task-level gated cell (owner's amendment of S6-2, 2026-10-12). The file is uploaded as it
/// is, in a `multipart/form-data` body naming the declared model; the span ends when the whole
/// JSON answer is in this process's memory. Every counted answer must equal the first one after
/// the warm-up byte for byte once its request number and its four timings are removed, and that
/// first answer must agree with the reference answer (the same photograph's answer from
/// TentaForge's CPU server) under the S3-6 task metric with the NMS near-tie rule ([`compare`]).
/// Every warm-up answer is compared with both and reported, and one failing the reference fails
/// the cell. A reference whose `jpeg_sha256` is not the upload's is refused before any request.
pub(crate) fn image_cell(
    model_name: &str,
    model_path: &Path,
    image_path: &Path,
    reference_path: &Path,
    address: &str,
    bearer_path: &Path,
    keep_alive: bool,
) -> io::Result<()> {
    image_checked_on(
        &PROFILE,
        model_name,
        image_path,
        reference_path,
        &mut Client::new(address, keep_alive),
        bearer_path,
        model_path,
    )
}

/// [`image_checked_on`] over one connection per request.
#[cfg(test)]
fn image_checked(
    profile: &Profile,
    model_name: &str,
    image_path: &Path,
    reference_path: &Path,
    address: &str,
    bearer_path: &Path,
    model_path: &Path,
) -> io::Result<()> {
    image_checked_on(
        profile,
        model_name,
        image_path,
        reference_path,
        &mut Client::new(address, false),
        bearer_path,
        model_path,
    )
}

/// `gate --image` under the collection rules `profile`, its verdict as the outcome.
fn image_checked_on(
    profile: &Profile,
    model_name: &str,
    image_path: &Path,
    reference_path: &Path,
    client: &mut Client<'_>,
    bearer_path: &Path,
    model_path: &Path,
) -> io::Result<()> {
    let file = std::fs::read(image_path)?;
    let reference = Reference::read(&std::fs::read(reference_path)?)?;
    reference.belongs_to(&file, image_path)?;
    println!(
        "tenta gate image reference={} reference_detections={} reference_candidates={} \
         jpeg_sha256=matches",
        reference_path.display(),
        reference.detections.len(),
        reference.candidates.len()
    );
    let form = detection_form(model_name, &file);
    let admit = |body: &[u8]| detection_of(body, model_name);
    outcome(closed_loop(
        &Cell {
            profile,
            kind: "image",
            route: "/v1/vision/detect",
            request_media: format!("multipart/form-data; boundary={BOUNDARY}"),
            answer_media: "application/json",
            admit: &admit,
            reference: Some(&reference),
        },
        model_name,
        model_path,
        image_path,
        &form,
        client,
        bearer_path,
    )?)
}

/// A detection answer of `model_name`, with its per-run fields removed.
fn detection_of(body: &[u8], model_name: &str) -> io::Result<Vec<u8>> {
    let expected = format!("\"object\":\"vision.detection\",\"model\":\"{model_name}\"");
    let kept = detection_without_run_fields(body)?;
    if !kept
        .windows(expected.len())
        .any(|w| w == expected.as_bytes())
    {
        return Err(io::Error::other("the answer is not this model's detection"));
    }
    Ok(kept)
}

/// One photograph of a `--cycle` list: its path, its prepared request and its reference.
struct Photograph {
    path: std::path::PathBuf,
    request: Request,
    reference: Reference,
    first: Option<Vec<u8>>,
}

/// The `--cycle` list: one `<jpeg> <reference>` pair per line, paths relative to the list's own
/// directory unless absolute; empty lines and lines starting with `#` are skipped.
fn cycle_list(list_path: &Path) -> io::Result<Vec<(std::path::PathBuf, std::path::PathBuf)>> {
    let text = std::fs::read_to_string(list_path)?;
    let base = list_path.parent().unwrap_or_else(|| Path::new("."));
    let mut pairs = Vec::new();
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut words = line.split_whitespace();
        match (words.next(), words.next(), words.next()) {
            (Some(image), Some(reference), None) => {
                pairs.push((base.join(image), base.join(reference)));
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("a --cycle line that is not `<jpeg> <reference>`: `{line}`"),
                ));
            }
        }
    }
    if pairs.len() != CYCLE_PHOTOGRAPHS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "a --cycle list names the {CYCLE_PHOTOGRAPHS} photographs of the gate, not {}",
                pairs.len()
            ),
        ));
    }
    Ok(pairs)
}

/// The gate's photographs as digests.
fn gate_photographs() -> Vec<[u8; 32]> {
    GATE_PHOTOGRAPHS
        .iter()
        .map(|hex| {
            let mut digest = [0_u8; 32];
            for (slot, pair) in digest
                .iter_mut()
                .zip(hex.as_bytes().as_chunks::<2>().0.iter())
            {
                *slot = std::str::from_utf8(pair)
                    .ok()
                    .and_then(|pair| u8::from_str_radix(pair, 16).ok())
                    .unwrap_or_default();
            }
            digest
        })
        .collect()
}

/// **The cycle's order** (PM reviews rounds 3 and 4): the photographs are exactly the gate's
/// (`expected`, by SHA-256) and distinct files, so
/// no request repeats the one before it, the last to the first of the next cycle included; and no
/// two face-free photographs (a reference without a detection) are consecutive, because a backend
/// that answers a request with the previous photograph's answer would answer one face-free
/// photograph with the other's equally empty, correct-looking answer.
fn cycle_order(photographs: &[([u8; 32], bool)], expected: &[[u8; 32]]) -> io::Result<()> {
    let refuse = |what: String| Err(io::Error::new(io::ErrorKind::InvalidInput, what));
    for (at, (digest, _)) in photographs.iter().enumerate() {
        if !expected.contains(digest) {
            return refuse(format!(
                "the --cycle list's photograph {} is not one of the gate's photographs (SHA-256)",
                at + 1
            ));
        }
        if photographs[..at].iter().any(|(other, _)| other == digest) {
            return refuse(format!(
                "the --cycle list names photograph {} twice (the same file)",
                at + 1
            ));
        }
    }
    if photographs.len() != expected.len() {
        return refuse(format!(
            "the --cycle list names {} of the gate's {} photographs",
            photographs.len(),
            expected.len()
        ));
    }
    for at in 0..photographs.len() {
        let next = (at + 1) % photographs.len();
        if photographs[at].1 && photographs[next].1 {
            return refuse(format!(
                "the --cycle list puts face-free photograph {} right after face-free photograph {}",
                next + 1,
                at + 1
            ));
        }
    }
    Ok(())
}

/// **`tenta gate --cycle <list> --bind <address> --bearer-file <file>`: the correctness cell**
/// (PM reviews rounds 2 and 3, 2026-10-13; mandatory in the S6 gate protocol). Realistic
/// traffic: the list names the gate's 24 photographs in an order where no two face-free ones are
/// consecutive ([`cycle_order`]); every request carries the next photograph, the list cycled
/// `CYCLES` times, so no two consecutive requests repeat an input. Every answer is held to its
/// own photograph's reference under the S3-6 rule with the NMS near-tie, and to that photograph's
/// first answer byte for byte (without its per-run fields). Spans are printed, not reduced: this
/// cell decides correctness, not speed. Any failing or disagreeing answer fails the cell.
#[cfg(test)]
pub(crate) fn cycle_cell(
    model_name: &str,
    model_path: &Path,
    list_path: &Path,
    address: &str,
    bearer_path: &Path,
) -> io::Result<()> {
    cycle_cell_kept(
        model_name,
        model_path,
        list_path,
        address,
        bearer_path,
        false,
    )
}

/// [`cycle_cell`], with `keep_alive` one connection kept for the next request (K11).
pub(crate) fn cycle_cell_kept(
    model_name: &str,
    model_path: &Path,
    list_path: &Path,
    address: &str,
    bearer_path: &Path,
    keep_alive: bool,
) -> io::Result<()> {
    cycle_checked_on(
        model_name,
        model_path,
        list_path,
        &mut Client::new(address, keep_alive),
        bearer_path,
        &gate_photographs(),
    )
}

/// [`cycle_checked_on`] over one connection per request.
#[cfg(test)]
fn cycle_checked(
    model_name: &str,
    model_path: &Path,
    list_path: &Path,
    address: &str,
    bearer_path: &Path,
    expected: &[[u8; 32]],
) -> io::Result<()> {
    cycle_checked_on(
        model_name,
        model_path,
        list_path,
        &mut Client::new(address, false),
        bearer_path,
        expected,
    )
}

/// The correctness cell over the photographs `expected` names, its verdict as the outcome.
fn cycle_checked_on(
    model_name: &str,
    model_path: &Path,
    list_path: &Path,
    client: &mut Client<'_>,
    bearer_path: &Path,
    expected: &[[u8; 32]],
) -> io::Result<()> {
    let verdict = cycle_run_on(
        model_name,
        model_path,
        list_path,
        client,
        bearer_path,
        expected,
    )?;
    if verdict == "correct" {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "the correctness cell failed: {verdict}"
        )))
    }
}

/// [`cycle_run_on`] over one connection per request.
#[cfg(test)]
fn cycle_run(
    model_name: &str,
    model_path: &Path,
    list_path: &Path,
    address: &str,
    bearer_path: &Path,
    expected: &[[u8; 32]],
) -> io::Result<&'static str> {
    cycle_run_on(
        model_name,
        model_path,
        list_path,
        &mut Client::new(address, false),
        bearer_path,
        expected,
    )
}

/// The correctness cell's requests and checks; returns its verdict.
fn cycle_run_on(
    model_name: &str,
    model_path: &Path,
    list_path: &Path,
    client: &mut Client<'_>,
    bearer_path: &Path,
    expected: &[[u8; 32]],
) -> io::Result<&'static str> {
    let address = client.address;
    let bearer = std::fs::read_to_string(bearer_path)?;
    let media = format!("multipart/form-data; boundary={BOUNDARY}");
    let mut photographs = Vec::new();
    let mut order = Vec::new();
    for (path, reference_path) in cycle_list(list_path)? {
        let file = std::fs::read(&path)?;
        let reference = Reference::read(&std::fs::read(&reference_path)?)?;
        reference.belongs_to(&file, &path)?;
        order.push((reference.jpeg_sha256, reference.detections.is_empty()));
        let form = detection_form(model_name, &file);
        photographs.push(Photograph {
            request: Request::with_connection(
                "/v1/vision/detect",
                &media,
                address,
                bearer.trim(),
                &form,
                client.keep_alive,
            ),
            path,
            reference,
            first: None,
        });
    }
    cycle_order(&order, expected)?;
    println!(
        "tenta gate cycle profile=tentaforge-tensor-graph-v1 route=/v1/vision/detect \
         address={address} model={model_name} model_path={} list={} photographs={} \
         cycles={CYCLES} references=jpeg_sha256-matched connection={}",
        model_path.display(),
        list_path.display(),
        photographs.len(),
        client.mode()
    );
    let mut answer = Answer::with_capacity(1 << 20);
    let (mut sequence, mut failing, mut disagreeing, mut ties) =
        (0_usize, 0_usize, 0_usize, 0_usize);
    for _ in 0..CYCLES {
        for photograph in &mut photographs {
            let spent = client.exchange(
                &photograph.request,
                "application/json",
                &mut answer,
                EXCHANGE_TIMEOUT,
            )?;
            sequence += 1;
            let kept = detection_of(&answer.body, model_name)?;
            let comparison = checked(&photograph.reference, &kept);
            let identical = match &photograph.first {
                None => {
                    photograph.first = Some(kept);
                    true
                }
                Some(first) => *first == kept,
            };
            failing += usize::from(!comparison.passes());
            disagreeing += usize::from(!identical);
            ties += usize::from(!comparison.ties.is_empty());
            println!(
                "tenta gate cycle request={sequence} server_request={} photo={} span_us={:.1} \
                 identical_to_photos_first={identical} against_reference={}",
                server_request(&answer.body).map_or_else(|| "?".to_owned(), |n| n.to_string()),
                photograph.path.display(),
                spent.as_secs_f64() * 1.0e6,
                comparison.describe()
            );
        }
    }
    let verdict = if failing > 0 {
        "error-answers-fail-reference"
    } else if disagreeing > 0 {
        "error-answers-disagree"
    } else {
        "correct"
    };
    println!(
        "tenta gate cycle cell requests={sequence} answers_failing_reference={failing} \
         answers_differing_from_photos_first={disagreeing} answers_with_nms_near_tie={ties} \
         connections={} resent={} verdict={verdict}",
        client.connections, client.resent
    );
    Ok(verdict)
}

/// The warm-up answers, kept as runs of consecutive identical answers until the first counted
/// answer exists to compare them with.
#[derive(Default)]
struct EarlyAnswers {
    runs: Vec<(usize, usize, Vec<u8>)>,
}

impl EarlyAnswers {
    fn push(&mut self, index: usize, kept: Vec<u8>) {
        match self.runs.last_mut() {
            Some((_, count, last)) if *last == kept => *count += 1,
            _ => self.runs.push((index, 1, kept)),
        }
    }

    /// Prints one line per run: its warm-up indices, whether it equals the first counted answer
    /// byte for byte and, with a reference, its S3-6 comparison; returns the number of warm-up
    /// answers that differ from the first counted answer and the number failing the reference.
    fn report(&self, kind: &str, first: &[u8], reference: Option<&Reference>) -> (usize, usize) {
        let (mut differing, mut failing) = (0, 0);
        for (start, count, kept) in &self.runs {
            let same = kept.as_slice() == first;
            let checked = reference.map(|reference| checked(reference, kept));
            if !same {
                differing += count;
            }
            if checked.as_ref().is_some_and(|c| !c.passes()) {
                failing += count;
            }
            println!(
                "tenta gate {kind} warmup_answers={start}..{} identical_to_first_counted={same}{}",
                start + count - 1,
                checked.map_or(String::new(), |c| format!(
                    " against_reference={}",
                    c.describe()
                )),
            );
        }
        (differing, failing)
    }
}

/// What a cell's verdict is decided from.
struct Agreement {
    disagreeing: usize,
    reference_fails: bool,
    warmup_failing: usize,
    cv: f64,
    counted: usize,
    counted_floor: usize,
}

/// **The cell's verdict**, correctness first: a counted answer that disagrees with the first, a
/// first answer that fails the reference, or **any warm-up answer that fails the reference** (PM
/// review round 2: the same bar as MIGraphX's, whose wrong answers came right after an input
/// change) is an error; then the profile's variation and count bounds.
fn verdict(a: &Agreement) -> &'static str {
    if a.disagreeing > 0 {
        "error-answers-disagree"
    } else if a.reference_fails {
        "error-answer-differs-from-reference"
    } else if a.warmup_failing > 0 {
        "error-warmup-answer-differs-from-reference"
    } else if a.cv > CV_BOUND {
        "not-a-result-cv"
    } else if a.counted < a.counted_floor {
        "not-a-result-count"
    } else {
        "result"
    }
}

/// A cell's verdict as the command's outcome: `result` succeeds, anything else is an error.
fn outcome(verdict: &str) -> io::Result<()> {
    if verdict == "result" {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "the cell is not a result: {verdict}"
        )))
    }
}

/// The profile's closed loop over one prepared request: warm-up, ten trials, the reduction, the
/// agreement check and, with a reference, the reference comparison, printed line by line.
/// Returns the cell's verdict.
fn closed_loop(
    cell: &Cell<'_>,
    model_name: &str,
    model_path: &Path,
    input_path: &Path,
    body: &[u8],
    client: &mut Client<'_>,
    bearer_path: &Path,
) -> io::Result<&'static str> {
    let (kind, profile) = (cell.kind, cell.profile);
    let address = client.address;
    let bearer = std::fs::read_to_string(bearer_path)?;
    let request = Request::with_connection(
        cell.route,
        &cell.request_media,
        address,
        bearer.trim(),
        body,
        client.keep_alive,
    );
    println!(
        "tenta gate {kind} profile=tentaforge-tensor-graph-v1 route={} address={address} \
         model={model_name} model_path={} input={} body_bytes={} \
         warmup=max({},{}s) trials={TRIAL_COUNT}x(max({},{}s)) \
         span=client-request-in-memory-to-whole-answer-in-memory connection={}",
        cell.route,
        model_path.display(),
        input_path.display(),
        body.len(),
        profile.warmup_inferences,
        profile.warmup.as_secs(),
        profile.trial_inferences,
        profile.trial.as_secs(),
        client.mode(),
    );
    let mut answer = Answer::with_capacity(1 << 20);
    let mut sequence = 0_usize;
    let mut one = |phase: &str, answer: &mut Answer| -> io::Result<(f64, Vec<u8>)> {
        let spent = client.exchange(&request, cell.answer_media, answer, EXCHANGE_TIMEOUT)?;
        sequence += 1;
        let kept = (cell.admit)(&answer.body)?;
        let ms = spent.as_secs_f64() * 1.0e3;
        match server_request(&answer.body) {
            Some(server) => println!(
                "tenta gate {kind} request={sequence} server_request={server} phase={phase} \
                 span_us={:.1}",
                ms * 1.0e3
            ),
            None => println!(
                "tenta gate {kind} request={sequence} phase={phase} span_us={:.1}",
                ms * 1.0e3
            ),
        }
        Ok((ms, kept))
    };
    let started = Instant::now();
    let mut warmup = 0_usize;
    let mut early = EarlyAnswers::default();
    while warmup < profile.warmup_inferences || started.elapsed() < profile.warmup {
        let (_, kept) = one("warmup", &mut answer)?;
        early.push(warmup, kept);
        warmup += 1;
    }
    let mut first: Option<Vec<u8>> = None;
    let mut against_reference: Option<Comparison> = None;
    let mut disagreeing = 0_usize;
    let mut p50s = Vec::with_capacity(TRIAL_COUNT);
    let mut counted = 0_usize;
    let mut tails = (0.0_f64, 0.0_f64);
    for trial in 0..TRIAL_COUNT {
        let phase = format!("trial{trial}");
        let mut spans = Vec::with_capacity(4096);
        let opened = Instant::now();
        while spans.len() < profile.trial_inferences || opened.elapsed() < profile.trial {
            let (ms, kept) = one(&phase, &mut answer)?;
            spans.push(ms);
            match &first {
                None => {
                    if let Some(reference) = cell.reference {
                        println!(
                            "tenta gate {kind} answer={}",
                            String::from_utf8_lossy(&answer.body)
                        );
                        let checked = checked(reference, &kept);
                        println!(
                            "tenta gate {kind} first_counted_answer against_reference={}",
                            checked.describe()
                        );
                        against_reference = Some(checked);
                    }
                    first = Some(kept);
                }
                Some(held) if *held != kept => disagreeing += 1,
                Some(_) => {}
            }
        }
        spans.sort_by(f64::total_cmp);
        let (p50, p90, p95) = (
            median(&spans),
            percentile(&spans, 0.90),
            percentile(&spans, 0.95),
        );
        println!(
            "tenta gate {kind} trial={trial} inferences={} p50_ms={p50:.4} p90_ms={p90:.4} \
             p95_ms={p95:.4}",
            spans.len()
        );
        counted += spans.len();
        tails.0 += p90 / TRIAL_COUNT as f64;
        tails.1 += p95 / TRIAL_COUNT as f64;
        p50s.push(p50);
    }
    let (early_differing, early_failing) =
        early.report(kind, first.as_deref().unwrap_or_default(), cell.reference);
    let reduction = reduce(&p50s);
    let verdict = verdict(&Agreement {
        disagreeing,
        reference_fails: against_reference.as_ref().is_some_and(|c| !c.passes()),
        warmup_failing: early_failing,
        cv: reduction.cv,
        counted,
        counted_floor: profile.counted_floor,
    });
    let reference_summary = against_reference.map_or(String::new(), |c| {
        format!(
            " reference={} nms_near_ties={} warmup_answers_failing_reference={early_failing}",
            if c.passes() { "pass" } else { "FAIL" },
            c.ties.len()
        )
    });
    println!(
        "tenta gate {kind} cell p50_ms={:.4} ci95_ms={:.4} cv_percent={:.2} p90_mean_ms={:.4} \
         p95_mean_ms={:.4} warmup={warmup} counted={counted} answers_disagreeing={disagreeing} \
         warmup_answers_differing={early_differing}{reference_summary} answer_bytes={} \
         connections={} resent={} verdict={verdict}",
        reduction.mean,
        reduction.half_width,
        100.0 * reduction.cv,
        tails.0,
        tails.1,
        first.as_ref().map_or(0, Vec::len),
        client.connections,
        client.resent,
    );
    Ok(verdict)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// The reduction is the profile's: the mean of the trial p50s, `t(9) · sd / √10`, `sd / mean`.
    /// Mutation: a population deviation (`/ n`) or a normal 1.96 changes both figures.
    #[test]
    fn the_cell_reduces_to_the_mean_of_trial_medians_with_a_student_interval() {
        let p50s = [1.0, 1.1, 0.9, 1.0, 1.05, 0.95, 1.0, 1.0, 1.02, 0.98];
        let r = reduce(&p50s);
        assert!((r.mean - 1.0).abs() < 1e-12);
        let sd = (0.0258_f64 / 9.0).sqrt();
        assert!((r.cv - sd).abs() < 1e-12, "{r:?}");
        assert!((r.half_width - T_975_DF9 * sd / 10_f64.sqrt()).abs() < 1e-12);
    }

    /// The median of an even count is the mean of the middle two; the nearest-rank percentile
    /// stays inside the samples.
    #[test]
    fn medians_and_percentiles_of_sorted_spans() {
        assert_eq!(median(&[1.0, 2.0, 3.0, 4.0]), 2.5);
        assert_eq!(median(&[1.0, 2.0, 3.0]), 2.0);
        let spans: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(percentile(&spans, 0.90), 91.0);
        assert_eq!(percentile(&spans, 0.95), 96.0);
        assert_eq!(percentile(&[7.0], 0.95), 7.0);
    }

    /// A frame's prefix names its model; anything else is refused.
    #[test]
    fn a_frame_prefix_names_its_model() {
        let mut frame = b"TFTRFRM1".to_vec();
        for word in [1_u32, 0, 5] {
            frame.extend_from_slice(&word.to_le_bytes());
        }
        frame.extend_from_slice(b"yunet\0\0\0");
        assert_eq!(frame_model(&frame).expect("a prefix"), "yunet");
        let mut wrong = frame.clone();
        wrong[8] = 2;
        assert!(frame_model(&wrong).is_err());
        assert!(frame_model(&frame[..22]).is_err());
        assert!(frame_model(b"TFTRFRM0").is_err());
    }

    /// Two runs of one image differ in the request number and the four timings, and in nothing
    /// else; removing exactly those leaves the detections. Mutation: keep the request number and
    /// every pair of answers disagrees.
    #[test]
    fn a_detection_answer_agrees_without_its_request_and_timings() {
        let one = |request: u32, wall: u32| {
            format!(
                "{{\"object\":\"vision.detection\",\"model\":\"yunet\",\"request\":{request},\
                 \"profile\":\"yunet-v1\",\"detections\":[],\"candidates_before_nms\":0,\
                 \"timings\":{{\"decode_wall_us\":{wall},\"run_wall_us\":1}}}}"
            )
        };
        let a = detection_without_run_fields(one(7, 10).as_bytes()).expect("kept");
        let b = detection_without_run_fields(one(12345, 99).as_bytes()).expect("kept");
        assert_eq!(a, b);
        assert_eq!(
            String::from_utf8(a).expect("text"),
            "{\"object\":\"vision.detection\",\"model\":\"yunet\",\"profile\":\"yunet-v1\",\
             \"detections\":[],\"candidates_before_nms\":0}"
        );
        assert!(detection_without_run_fields(b"{\"object\":1}").is_err());
    }

    /// The upload is the form the task route reads: the model, then the file, then the close.
    #[test]
    fn the_detection_form_names_the_model_then_carries_the_file() {
        let form = detection_form("yunet", b"\xFF\xD8jpeg");
        let text = String::from_utf8_lossy(&form);
        let model = text
            .find("name=\"model\"\r\n\r\nyunet\r\n")
            .expect("model part");
        let file = text.find("name=\"file\"").expect("file part");
        assert!(model < file);
        assert!(form.ends_with(format!("jpeg\r\n--{BOUNDARY}--\r\n").as_bytes()));
    }

    fn found(score: f64, bbox: [f64; 4], landmark: [f64; 2]) -> Found {
        Found {
            score,
            bbox,
            landmarks: vec![Some(landmark); 5],
        }
    }

    fn reference(detections: Vec<Found>, candidates: Vec<Found>) -> Reference {
        Reference {
            detections,
            candidates,
            jpeg_sha256: [0; 32],
        }
    }

    /// A 100 × 100 box shifted `x` px right of `[1000, 1000, 1100, 1100]`, landmarks at its
    /// centre: IoU `(100 − x) / (100 + x)` with the unshifted one.
    fn shifted(score: f64, x: f64) -> Found {
        shifted_from(score, x, 1000.0)
    }

    /// The same box with its unshifted left edge at `base`.
    fn shifted_from(score: f64, x: f64, base: f64) -> Found {
        found(
            score,
            [base + x, 1000.0, base + 100.0 + x, 1100.0],
            [base + 50.0 + x, 1050.0],
        )
    }

    /// The shift that gives IoU `v` with the unshifted box.
    fn at_iou(v: f64) -> f64 {
        100.0 * (1.0 - v) / (1.0 + v)
    }

    /// **The S3-6 rule on two final answers, with the NMS near-tie (PM reviews rounds 2 and 3)**
    /// (with the next test, the cases of `s6_task_compare.py --selftest`; p21 in miniature and the round-2
    /// critic's counterexample). Equal answers pass. A survivor swap passes as one named near-tie
    /// only when the answer's survivor is a suppressed pre-NMS candidate of the reference (box and
    /// landmarks), that candidate overlaps the reference's survivor (IoU ≥ 0.3), the reference's
    /// own gap is at most 10⁻³ and the answer's score is the candidate's within 10⁻³. Everything
    /// else that differs fails: a swap to a box no candidate has; identical scores with the box
    /// shifted ~20 % and the landmarks at (0, 0); an answer score 1.1·10⁻³ off the candidate; a
    /// reference gap of 1.1·10⁻³ or 0.03; a swap to a candidate another survivor suppressed;
    /// landmarks off the candidate; a landmark 7.8 % off at
    /// IoU 1; a missing landmark; a different count; a matched score drift of 1.1·10⁻³; a second
    /// tie in one photograph. A near-threshold score is named and removed.
    ///
    /// **Mutation.** Drop the candidate match, the survivor's own suppression overlap, the
    /// reference-gap bound, the answer-to-candidate
    /// drift bound, the matched drift bound, the landmark check on the candidate, the one-tie
    /// limit, or the landmark-count check; or widen either 10⁻³ bound to 1.5·10⁻³: a case below
    /// flips.
    #[test]
    fn the_s3_6_rule_admits_only_a_survivor_swap_the_reference_itself_nearly_made() {
        let face = found(0.730_285, [100.0, 100.0, 140.0, 150.0], [120.0, 120.0]);
        let other = found(0.9, [300.0, 300.0, 360.0, 380.0], [330.0, 330.0]);
        // The reference's own suppressed rival: 6.5 px along, IoU ≈ 0.72 with `face`.
        let rival = found(0.730_278, [106.5, 100.0, 146.5, 150.0], [126.5, 120.0]);
        let golden = reference(
            vec![other.clone(), face.clone()],
            vec![other.clone(), face.clone(), rival.clone()],
        );
        let swapped = found(0.730_205, rival.bbox, [126.5, 120.0]);
        let with = |second: Found| compare(&golden, &[other.clone(), second]);
        assert!(with(face.clone()).passes());
        let tie = with(swapped.clone());
        assert!(tie.passes(), "{}", tie.describe());
        assert_eq!(tie.ties.len(), 1);
        let near = with(found(0.729_378, rival.bbox, [126.5, 120.0]));
        assert!(
            near.passes(),
            "0.9e-3 off the candidate: {}",
            near.describe()
        );
        let cases = [
            (
                "a swap to a box the reference never had",
                found(0.730_205, [112.0, 100.0, 152.0, 150.0], [132.0, 120.0]),
            ),
            (
                "the critic's: identical score, box shifted ~20 %, landmarks at (0, 0)",
                found(0.730_285, [108.0, 100.0, 148.0, 150.0], [0.0, 0.0]),
            ),
            (
                "an answer score 1.1e-3 off the candidate",
                found(0.729_178, rival.bbox, [126.5, 120.0]),
            ),
            (
                "landmarks off the candidate",
                found(0.730_205, rival.bbox, [126.5, 128.0]),
            ),
            (
                "a matched score drift of 1.1e-3",
                found(0.729_185, face.bbox, [120.0, 120.0]),
            ),
        ];
        for (name, answer) in cases {
            let failed = with(answer);
            assert!(!failed.passes(), "{name}: {}", failed.describe());
            assert!(failed.ties.is_empty(), "{name}");
        }
        let drift = with(found(0.729_385, face.bbox, [120.0, 120.0]));
        assert!(drift.passes(), "0.9e-3 drift: {}", drift.describe());
        let mut moved = face.clone();
        moved.landmarks[3] = Some([120.0, 123.12]);
        assert!(!with(moved).passes());
        let mut short = face.clone();
        short.landmarks.pop();
        assert!(!with(short).passes());
        assert!(!compare(&golden, std::slice::from_ref(&other)).passes());
        let edge = found(0.5, [500.0, 500.0, 520.0, 520.0], [510.0, 510.0]);
        let named = compare(&golden, &[other.clone(), face.clone(), edge]);
        assert!(named.passes(), "{}", named.describe());
        assert_eq!(named.near_threshold, vec![0.5]);
        // The reference's own gap: 0.9e-3 is a tie; 1.1e-3 and 0.03 are no coin toss.
        for (gap, expect) in [(0.9e-3, true), (1.1e-3, false), (0.030_285, false)] {
            let c = found(0.730_285 - gap, rival.bbox, [126.5, 120.0]);
            let far = reference(
                vec![other.clone(), face.clone()],
                vec![other.clone(), face.clone(), c.clone()],
            );
            let got = compare(&far, &[other.clone(), c]);
            assert_eq!(got.passes(), expect, "gap {gap}: {}", got.describe());
        }
        // A swap to a candidate the survivor never suppressed (another survivor did): no tie.
        let elsewhere = found(0.730_280, [306.5, 300.0, 366.5, 380.0], [336.5, 330.0]);
        let other_suppressed = reference(
            vec![other.clone(), face.clone()],
            vec![other.clone(), face.clone(), elsewhere.clone()],
        );
        let got = compare(&other_suppressed, &[other.clone(), elsewhere]);
        assert!(!got.passes(), "{}", got.describe());
        // Two swaps in one photograph: the first is a tie, the second fails.
        let face2 = found(0.700_100, [200.0, 100.0, 240.0, 150.0], [220.0, 120.0]);
        let rival2 = found(0.700_090, [206.5, 100.0, 246.5, 150.0], [226.5, 120.0]);
        let golden2 = reference(
            vec![other.clone(), face.clone(), face2.clone()],
            vec![other.clone(), face, rival, face2, rival2.clone()],
        );
        let two = compare(
            &golden2,
            &[
                other,
                swapped,
                found(0.700_000, rival2.bbox, [226.5, 120.0]),
            ],
        );
        assert!(!two.passes(), "{}", two.describe());
        assert_eq!((two.ties.len(), two.failures.len()), (1, 1));
    }

    /// **S3-6 step 3: near-threshold suppression decisions** (the same cases as
    /// `s6_task_compare.py --selftest`). The reference suppressed a box at IoU 0.3005 that the
    /// answer kept: the box leaves both sides, named, and the answer passes; at 0.3015 it does
    /// not. The reference kept a box at IoU 0.2995 that the answer suppressed: it leaves both
    /// sides; at 0.2985 it does not. An answer-side pair is admitted only when a pair of reference
    /// candidates matching it lies in the window too (round 4): a box at IoU 0.2995 or 0.2985
    /// beside one the reference suppressed at 0.31 is not, and neither is the critic's fabricated
    /// box at IoU 0.3 with a real face, alone or beside a genuine reference-side decision. What a
    /// dropped box may have suppressed leaves with it (its dependents): a survivor the answer lost
    /// to a dropped box, and a survivor swap behind a dropped box, pass. At most two decisions per
    /// photograph. A reference whose candidates do not give its detections through NMS passes
    /// nothing and is refused when read.
    ///
    /// **Mutation.** Drop the reference's decisions, the answer-side admission check, the
    /// dependents, the cap, either end of the `[0.299, 0.301]` window, or the replay's
    /// reproduction check: a case below flips.
    #[test]
    fn a_near_threshold_suppression_decision_is_named_and_leaves_both_sides() {
        let keep = shifted(0.9, 0.0);
        for (v, expect) in [(0.3005, true), (0.3015, false)] {
            let c = shifted(0.8, at_iou(v));
            let golden = reference(vec![keep.clone()], vec![keep.clone(), c.clone()]);
            let got = compare(&golden, &[keep.clone(), c]);
            assert_eq!(
                got.passes(),
                expect,
                "suppressed at {v}: {}",
                got.describe()
            );
            assert_eq!(!got.near_nms.is_empty(), expect, "{v}");
        }
        for (v, expect) in [(0.2995, true), (0.2985, false)] {
            let c = shifted(0.8, at_iou(v));
            let golden = reference(vec![keep.clone(), c.clone()], vec![keep.clone(), c]);
            let got = compare(&golden, std::slice::from_ref(&keep));
            assert_eq!(got.passes(), expect, "kept at {v}: {}", got.describe());
        }
        let clear = reference(
            vec![keep.clone()],
            vec![keep.clone(), shifted(0.8, at_iou(0.31))],
        );
        for v in [0.2995, 0.2985] {
            let got = compare(&clear, &[keep.clone(), shifted(0.8, at_iou(v))]);
            assert!(!got.passes(), "answer kept at {v}: {}", got.describe());
        }
        // ... nor beside one the reference suppressed at 0.3015, just outside the window, although
        // the answer's box matches that candidate.
        let outside = reference(
            vec![keep.clone()],
            vec![keep.clone(), shifted(0.8, at_iou(0.3015))],
        );
        let got = compare(&outside, &[keep.clone(), shifted(0.8, at_iou(0.2995))]);
        assert!(!got.passes(), "outside the window: {}", got.describe());
        // A dependent in the window's lower margin: the reference suppressed ch (0.3005) and kept
        // cl, 0.2995 from ch; the answer kept ch (0.2995) and suppressed cl.
        let ch = shifted(0.8, at_iou(0.3005));
        let cl = shifted(0.7, at_iou(0.3005) + at_iou(0.2995));
        let margin = reference(vec![keep.clone(), cl.clone()], vec![keep.clone(), ch, cl]);
        let got = compare(&margin, &[keep.clone(), shifted(0.8, at_iou(0.2995))]);
        assert!(got.passes(), "a dependent at 0.2995: {}", got.describe());
        // The critic's fabricated boxes.
        let alone = reference(vec![keep.clone()], vec![keep.clone()]);
        let fabricated = compare(&alone, &[keep.clone(), shifted(0.8, at_iou(0.3))]);
        assert!(!fabricated.passes(), "{}", fabricated.describe());
        assert_eq!(fabricated.unadmitted_near_nms.len(), 1);
        let real = shifted(0.8, at_iou(0.2995));
        let beside = reference(vec![keep.clone(), real.clone()], vec![keep.clone(), real]);
        let two_sided = compare(&beside, &[keep.clone(), shifted(0.8, -at_iou(0.3))]);
        assert!(!two_sided.passes(), "{}", two_sided.describe());
        // Dependents: the reference suppressed x (0.3005) and kept y, which only x overlaps; the
        // answer kept x (0.2995) and so suppressed y.
        let x = shifted(0.8, at_iou(0.3005));
        let y = shifted(0.7, at_iou(0.3005) + 33.0);
        let lost = reference(vec![keep.clone(), y.clone()], vec![keep.clone(), x, y]);
        let got = compare(&lost, &[keep.clone(), shifted(0.8, at_iou(0.2995))]);
        assert!(
            got.passes(),
            "a dropped box's dependent: {}",
            got.describe()
        );
        // A survivor swap behind a dropped box: d dropped (0.2995 with keep), its rival c in the
        // answer.
        let d = shifted(0.8, at_iou(0.2995));
        let c = shifted(0.799_95, at_iou(0.2995) + 6.5);
        let behind = reference(
            vec![keep.clone(), d.clone()],
            vec![keep.clone(), d, c.clone()],
        );
        let mut swapped = c;
        swapped.score = 0.799_90;
        let got = compare(&behind, &[keep.clone(), swapped]);
        assert!(
            got.passes(),
            "a swap behind a dropped box: {}",
            got.describe()
        );
        // At most two decisions per photograph.
        for (n, expect) in [(2, true), (3, false)] {
            let ks: Vec<Found> = (0..n)
                .map(|i| shifted_from(0.9, 0.0, 1000.0 + 500.0 * f64::from(i)))
                .collect();
            let mut cs = ks.clone();
            cs.extend(
                (0..n).map(|i| shifted_from(0.8, at_iou(0.3005), 1000.0 + 500.0 * f64::from(i))),
            );
            let got = compare(&reference(ks.clone(), cs), &ks);
            assert_eq!(got.passes(), expect, "{n} decisions: {}", got.describe());
        }
        let face = found(0.730_285, [100.0, 100.0, 140.0, 150.0], [120.0, 120.0]);
        let unreproduced = reference(vec![keep.clone(), face.clone()], vec![keep.clone()]);
        let got = compare(&unreproduced, &[keep, face]);
        assert!(got.unreproduced && !got.passes(), "{}", got.describe());
        assert!(
            Reference::read(
                br#"{"detections":[{"score":0.9,"box":[1,2,3,4],"landmarks":[]}],"candidates":[],"jpeg_sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}"#
            )
            .is_err()
        );
    }

    /// **A reference names its photograph by SHA-256 and carries its candidates**; the gate refuses
    /// it for another upload, and an answer it cannot read fails rather than passes. The digest is
    /// FIPS 180-4's: the two standard short vectors and one of more than a block.
    ///
    /// **Mutation.** Skip the photograph check (another file is accepted), let an unreadable answer
    /// pass, or break the message-length padding (the long vector changes).
    #[test]
    fn a_reference_belongs_to_one_photograph_and_an_unreadable_answer_fails() {
        let hex = |digest: [u8; 32]| -> String {
            digest.iter().map(|byte| format!("{byte:02x}")).collect()
        };
        assert_eq!(
            hex(sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let million = vec![b'a'; 1_000_000];
        assert_eq!(
            hex(sha256(&million)),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
        let golden = format!(
            "{{\"detections\":[{{\"score\":0.9,\"box\":[1,2,3,4],\"landmarks\":[[1,2]]}}],\
             \"candidates\":[{{\"score\":0.9,\"box\":[1,2,3,4],\"landmarks\":[[1,2]]}}],\
             \"jpeg_sha256\":\"{}\"}}",
            hex(sha256(b"abc"))
        );
        let read = Reference::read(golden.as_bytes()).expect("a reference");
        assert_eq!(read.detections.len(), 1);
        assert!(read.belongs_to(b"abc", Path::new("p.jpg")).is_ok());
        assert!(read.belongs_to(b"abd", Path::new("p.jpg")).is_err());
        assert!(Reference::read(br#"{"detections":[],"candidates":[]}"#).is_err());
        assert!(!checked(&read, b"not json").passes());
        assert!(!checked(&read, br#"{"detections":[]}"#).passes());
    }

    /// **A detection answer reads into scores, boxes and landmarks**, `null` for an absent
    /// landmark; malformed or overly nested JSON is refused, never guessed at.
    ///
    /// **Mutation.** Drop the depth bound (the nested case parses) or accept trailing bytes.
    #[test]
    fn a_detection_answer_reads_strictly() {
        let text = br#"{"object":"vision.detection","model":"yunet","detections":[{"score":0.951462,"box":[1033.8352,413.14163,1469.0563,1093.2435],"landmarks":[[1161.4608,671.89166],null,[1,2],[3,4],[5e0,-6.5]]}],"candidates_before_nms":9}"#;
        let list = detections(text).expect("an answer");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].score, 0.951462);
        assert_eq!(list[0].bbox[3], 1093.2435);
        assert_eq!(list[0].landmarks[1], None);
        assert_eq!(list[0].landmarks[4], Some([5.0, -6.5]));
        assert!(
            detections(br#"{"detections":[]}"#)
                .expect("empty")
                .is_empty()
        );
        for bad in [
            &br#"{"detections":[]} x"#[..],
            br#"{"detections":[{"score":1,"box":[1,2,3]}]}"#,
            br#"{"detections":[{"score":01,"box":[1,2,3,4]}]}"#,
            br#"{"detections":"none"}"#,
            br#"{"detections":[{"score":1e999,"box":[1,2,3,4]}]}"#,
        ] {
            assert!(detections(bad).is_err(), "{}", String::from_utf8_lossy(bad));
        }
        let deep = format!("{}{}", "[".repeat(40), "]".repeat(40));
        assert!(JsonReader::parse(deep.as_bytes()).is_err());
        assert_eq!(
            server_request(
                br#"{"object":"vision.detection","model":"y","request":21051,"profile":"p"}"#
            ),
            Some(21051)
        );
    }

    /// **The answer head must end within 4096 bytes**, checked while it is searched: a terminator
    /// that ends at byte 4096 is accepted, one past it is refused, and a short head waits.
    ///
    /// **Mutation.** Search the whole buffer (the late terminator is accepted).
    #[test]
    fn the_answer_head_ends_within_its_limit() {
        let mut head = vec![b'a'; HEAD_LIMIT - 4];
        head.extend_from_slice(b"\r\n\r\n");
        assert_eq!(head_end(&head).expect("ends"), Some(HEAD_LIMIT));
        let mut late = vec![b'a'; HEAD_LIMIT - 3];
        late.extend_from_slice(b"\r\n\r\n");
        assert!(head_end(&late).is_err());
        assert_eq!(head_end(b"HTTP/1.1 200 OK\r\n").expect("waits"), None);
    }

    /// One loopback server that answers each connection with `answer` (or not at all).
    fn serve_once(answer: Option<Vec<u8>>) -> (String, std::thread::JoinHandle<()>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port");
        let address = listener.local_addr().expect("its address").to_string();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("one client");
            let mut request = [0_u8; 4096];
            let _ = stream.read(&mut request);
            match answer {
                Some(bytes) => {
                    let _ = stream.write_all(&bytes);
                }
                None => std::thread::sleep(Duration::from_millis(600)),
            }
        });
        (address, handle)
    }

    /// A server that keeps its connections: it answers `per_connection` requests on each
    /// connection (`Connection: keep-alive`), then reads the next request's bytes and closes
    /// without an answer, as a server's idle close crossing a request does. Ends after `total`
    /// answers.
    fn keeping_server(
        per_connection: usize,
        total: usize,
    ) -> (String, std::thread::JoinHandle<usize>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port");
        let address = listener.local_addr().expect("its address").to_string();
        let handle = std::thread::spawn(move || {
            let mut answered = 0;
            let mut connections = 0;
            while answered < total {
                let (mut stream, _) = listener.accept().expect("a client");
                connections += 1;
                let mut served = 0;
                loop {
                    let mut request = [0_u8; 4096];
                    if matches!(stream.read(&mut request), Ok(0) | Err(_)) {
                        break;
                    }
                    if served == per_connection || answered == total {
                        break;
                    }
                    let body = "{}";
                    let _ = stream.write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \
                             {}\r\nConnection: keep-alive\r\n\r\n{body}",
                            body.len()
                        )
                        .as_bytes(),
                    );
                    served += 1;
                    answered += 1;
                }
            }
            connections
        });
        (address, handle)
    }

    /// **`--keep-alive` reuses one connection while the server keeps it, and sends a request
    /// again on a new one when a kept connection is closed before any answer byte** (K11): five
    /// requests to a server that closes after three take two connections and one resend; the
    /// request carries no `Connection: close`. Without it every request has its own connection.
    ///
    /// **Mutations.** Never keep the connection (five connections), or fail on an idle close
    /// instead of resending (an error).
    #[test]
    fn keep_alive_reuses_the_connection_and_resends_after_an_idle_close() {
        let (address, server) = keeping_server(3, 5);
        let mut client = Client::new(&address, true);
        let request = Request::with_connection("/v1/vision/detect", "x/y", "x", "b", b"{}", true);
        assert!(!String::from_utf8_lossy(&request.bytes).contains("Connection: close"));
        let mut answer = Answer::with_capacity(16);
        for _ in 0..5 {
            client
                .exchange(&request, "application/json", &mut answer, EXCHANGE_TIMEOUT)
                .expect("answered");
        }
        assert_eq!((client.connections, client.resent), (2, 1));
        drop(client);
        assert_eq!(server.join().expect("the server"), 2);
        let request = Request::over("/v1/vision/detect", "x/y", "x", "b", b"{}");
        assert!(String::from_utf8_lossy(&request.bytes).contains("\r\nConnection: close\r\n"));
        let (address, server) = keeping_server(3, 3);
        let mut client = Client::new(&address, false);
        for _ in 0..3 {
            client
                .exchange(&request, "application/json", &mut answer, EXCHANGE_TIMEOUT)
                .expect("answered");
        }
        assert_eq!(
            (client.connections, client.resent),
            (3, 0),
            "one per request"
        );
        drop(client);
        assert_eq!(server.join().expect("the server"), 3);
    }

    /// An answer head ends its connection exactly when it names `close`.
    #[test]
    fn an_answer_head_that_closes_is_read_as_one() {
        assert!(closes(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n"));
        assert!(closes(
            b"HTTP/1.1 200 OK\r\nconnection: Keep-Alive, Close\r\n\r\n"
        ));
        assert!(!closes(
            b"HTTP/1.1 200 OK\r\nConnection: keep-alive\r\n\r\n"
        ));
        assert!(!closes(b"HTTP/1.1 200 OK\r\n\r\n"));
    }

    /// **A Content-Length above the cap is refused before the body is allocated**, and the whole
    /// exchange keeps one deadline: a server that sends its head and then one byte every 40 ms is
    /// cut off when the deadline ends, although no single read waits long.
    ///
    /// **Mutation.** Remove the cap check (the body is resized to the declared length first) or
    /// give each read the whole limit again (the trickle runs to its end and is answered).
    #[test]
    fn an_exchange_caps_the_answer_and_keeps_one_whole_deadline() {
        let request = Request::over("/v1/vision/detect", "text/plain", "x", "b", b"body");
        let huge = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{{}}",
            BODY_LIMIT + 1
        );
        let (address, server) = serve_once(Some(huge.into_bytes()));
        let mut answer = Answer::with_capacity(16);
        let refused = exchange(
            &address,
            &request,
            "application/json",
            &mut answer,
            EXCHANGE_TIMEOUT,
        )
        .expect_err("over the cap");
        assert!(refused.to_string().contains("exceeds"), "{refused}");
        assert!(answer.body.capacity() < 1 << 20);
        server.join().expect("the server thread");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port");
        let address = listener.local_addr().expect("its address").to_string();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("one client");
            let mut request = [0_u8; 4096];
            let _ = stream.read(&mut request);
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 20\r\n\r\n",
            );
            for _ in 0..20 {
                std::thread::sleep(Duration::from_millis(40));
                if stream.write_all(b" ").is_err() {
                    break;
                }
            }
        });
        let timed_out = exchange(
            &address,
            &request,
            "application/json",
            &mut answer,
            Duration::from_millis(300),
        )
        .expect_err("the trickle outlives the deadline");
        assert!(
            matches!(
                timed_out.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ),
            "{timed_out:?}"
        );
        server.join().expect("the server thread");
    }

    /// **One warm-up answer failing the reference fails the cell**, as a failing first answer or a
    /// disagreeing counted answer does; a clean cell is a result.
    ///
    /// **Mutation.** Drop the warm-up branch: the second case becomes a result.
    #[test]
    fn a_warmup_answer_failing_the_reference_fails_the_cell() {
        let clean = Agreement {
            disagreeing: 0,
            reference_fails: false,
            warmup_failing: 0,
            cv: 0.01,
            counted: 1000,
            counted_floor: PROFILE.counted_floor,
        };
        assert_eq!(verdict(&clean), "result");
        let warm = Agreement {
            warmup_failing: 1,
            ..clean
        };
        assert_eq!(verdict(&warm), "error-warmup-answer-differs-from-reference");
        let first = Agreement {
            reference_fails: true,
            warmup_failing: 0,
            ..warm
        };
        assert_eq!(verdict(&first), "error-answer-differs-from-reference");
    }

    /// **A `--cycle` list is the gate's 24 `<jpeg> <reference>` pairs**, relative to the list.
    ///
    /// **Mutation.** Accept another count (the 2- and 23-line lists are read).
    #[test]
    fn a_cycle_list_names_the_gates_photographs_and_their_references() {
        let dir = std::env::temp_dir().join(format!("tenta-gate-cycle-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let list = dir.join("list.txt");
        let lines = |n: usize| -> String {
            (1..=n)
                .map(|k| format!("p{k:02}.jpg g/p{k:02}.json\n"))
                .collect()
        };
        std::fs::write(&list, format!("# photographs\n\n{}", lines(24))).expect("a list");
        let pairs = cycle_list(&list).expect("24 pairs");
        assert_eq!(pairs.len(), 24);
        assert_eq!(pairs[1].1, dir.join("g/p02.json"));
        for n in [2, 23, 25] {
            std::fs::write(&list, lines(n)).expect("a list");
            assert!(cycle_list(&list).is_err(), "{n} lines");
        }
        std::fs::write(&list, format!("p01.jpg\n{}", lines(23))).expect("a list");
        assert!(cycle_list(&list).is_err());
        std::fs::remove_dir_all(&dir).expect("the scratch directory");
    }

    /// **The cycle's order: the gate's photographs, distinct, no two face-free ones consecutive**
    /// (PM reviews rounds 3 and 4), the wrap from the last photograph to the first included. The
    /// S6 order (p01 p05 p02 p06 p03 p07 p04 p08 … p24, face-free p01–p04 and p12) is accepted;
    /// p01–p24 in turn, a repeated file, a file that is not one of the gate's, 23 of the 24, and a
    /// face-free first after a face-free last are refused.
    ///
    /// **Mutation.** Drop the gate-set check, the count check, the distinct-file check, the
    /// face-free check, or the wrap-around.
    #[test]
    fn a_cycle_interleaves_face_free_photographs_and_repeats_none() {
        let free = |k: usize| [1, 2, 3, 4, 12].contains(&k);
        let entry = |k: usize| ([k as u8; 32], free(k));
        let expected: Vec<[u8; 32]> = (1..=24).map(|k| [k as u8; 32]).collect();
        let s6: Vec<_> = S6_CYCLE.iter().map(|&k| entry(k)).collect();
        assert!(cycle_order(&s6, &expected).is_ok());
        let natural: Vec<_> = (1..=24).map(entry).collect();
        assert!(cycle_order(&natural, &expected).is_err());
        let mut repeated = s6.clone();
        repeated[23] = entry(23);
        assert!(cycle_order(&repeated, &expected).is_err());
        let mut stranger = s6.clone();
        stranger[23] = ([99; 32], false);
        assert!(
            cycle_order(&stranger, &expected).is_err(),
            "not a gate photograph"
        );
        assert!(cycle_order(&s6[..23], &expected).is_err(), "23 of 24");
        let mut wrap = s6.clone();
        wrap.rotate_left(1); // p05 … p24 p01: fine; now move a face-free photograph last.
        assert!(cycle_order(&wrap, &expected).is_ok());
        let mut last = s6;
        let p12 = last.iter().position(|e| e.0[0] == 12).expect("p12");
        let moved = last.remove(p12);
        last.push(moved);
        assert!(
            cycle_order(&last, &expected).is_err(),
            "p12 last, p01 first"
        );
        // The production set is the 24 goldens' photographs.
        let gate = gate_photographs();
        assert_eq!(gate.len(), 24);
        assert_eq!(gate[0][..4], [0xc7, 0x86, 0x90, 0x93]);
        assert!(gate.iter().all(|d| d != &[0; 32]));
    }

    /// The S6 cycle order, as `tools/s6_task_cpu_server.sh` writes it.
    const S6_CYCLE: [usize; 24] = [
        1, 5, 2, 6, 3, 7, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    ];

    /// The fake photographs' detections: none for the face-free ones, one face per photograph
    /// elsewhere, each at its own place.
    fn fake_detections(k: usize) -> Vec<Found> {
        if [1, 2, 3, 4, 12].contains(&k) {
            return Vec::new();
        }
        let x = 40.0 * k as f64;
        vec![found(0.9, [x, 10.0, x + 30.0, 50.0], [x + 15.0, 30.0])]
    }

    fn json_of(found: &[Found]) -> String {
        let items: Vec<String> = found
            .iter()
            .map(|d| {
                let marks: Vec<String> = d
                    .landmarks
                    .iter()
                    .map(|p| p.map_or("null".to_owned(), |[x, y]| format!("[{x},{y}]")))
                    .collect();
                format!(
                    "{{\"score\":{},\"box\":[{},{},{},{}],\"landmarks\":[{}]}}",
                    d.score,
                    d.bbox[0],
                    d.bbox[1],
                    d.bbox[2],
                    d.bbox[3],
                    marks.join(",")
                )
            })
            .collect();
        format!("[{}]", items.join(","))
    }

    /// A wrong answer for photograph `k`: its face moved by a third of its width, or a face
    /// where there is none.
    fn wrong_detections(k: usize) -> Vec<Found> {
        let mut wrong = fake_detections(k);
        match wrong.first_mut() {
            Some(d) => {
                d.bbox[0] += 10.0;
                d.bbox[2] += 10.0;
            }
            None => wrong.push(found(0.8, [5.0, 5.0, 25.0, 25.0], [15.0, 15.0])),
        }
        wrong
    }

    /// Reads one HTTP request (head and `Content-Length` body) from a test client.
    fn read_request(stream: &mut std::net::TcpStream) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        let mut chunk = [0_u8; 4096];
        loop {
            if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&bytes[..end]).to_ascii_lowercase();
                let length: usize = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse().ok())?;
                if bytes.len() >= end + 4 + length {
                    return Some(bytes.split_off(end + 4));
                }
            }
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => return None,
                Ok(n) => bytes.extend_from_slice(&chunk[..n]),
            }
        }
    }

    /// How a fake detection server answers the first requests after a photograph switch.
    #[derive(Clone, Copy)]
    pub(crate) enum Defect {
        /// Always right.
        Healthy,
        /// MIGraphX's (evidence §1d): the previous photograph's answer, then a wrong one, then
        /// right.
        Stale,
        /// A wrong answer for the new photograph, then right.
        Wrong,
    }

    /// **A loopback detection server**, healthy or with one of the defects of [`Defect`]. It
    /// starts as if its last request had carried photograph `previous` (a cell before this one).
    /// Photographs are told apart by the marker in the fake file. Each connection has a thread and a
    /// read limit, so one that says nothing holds no other up.
    pub(crate) fn detection_server(previous: usize, defect: Defect) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback port");
        let address = listener.local_addr().expect("its address").to_string();
        std::thread::spawn(move || {
            // the last photograph, how many answers it has had since the switch to it, and the requests
            let shown = Arc::new(Mutex::new((previous, 3_usize, 0_u64)));
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                if stream.set_read_timeout(Some(EXCHANGE_TIMEOUT)).is_err() {
                    continue;
                }
                let shown = Arc::clone(&shown);
                // one connection carries many requests (a `--keep-alive` client), answered in order until the client closes it:
                // a client that opens a connection a request would take thousands of loopback ports in one run, and the
                // ephemeral range is 16,384 wide on Windows
                std::thread::spawn(move || {
                    while let Some(body) = read_request(&mut stream) {
                        let Some(photo) = (1..=24).find(|k| {
                            let marker = format!("fake-photo-{k:02};");
                            body.windows(marker.len()).any(|w| w == marker.as_bytes())
                        }) else {
                            break;
                        };
                        let (stale, streak, request) = {
                            let mut shown = shown.lock().expect("the server's state");
                            let (last, streak, request) = *shown;
                            let streak = if photo == last { streak + 1 } else { 1 };
                            *shown = (photo, streak, request + 1);
                            (last, streak, request + 1)
                        };
                        let detections = match (defect, streak) {
                            (Defect::Stale, 1) => fake_detections(stale),
                            (Defect::Stale, 2) | (Defect::Wrong, 1) => wrong_detections(photo),
                            _ => fake_detections(photo),
                        };
                        let answer = format!(
                            "{{\"object\":\"vision.detection\",\"model\":\"yunet\",\"request\":{request},\
                             \"profile\":\"yunet-v1\",\"detections\":{},\"candidates_before_nms\":{},\
                             \"timings\":{{\"decode_wall_us\":1,\"run_wall_us\":2}}}}",
                            json_of(&detections),
                            detections.len()
                        );
                        let head = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                            answer.len()
                        );
                        let _ = stream.write_all((head + &answer).as_bytes());
                    }
                });
            }
        });
        address
    }

    /// Writes the 24 fake photographs, their references, the S6-order cycle list and a bearer
    /// file into a scratch directory; returns it and the fake photographs' digests.
    pub(crate) fn fake_photographs(name: &str) -> (std::path::PathBuf, Vec<[u8; 32]>) {
        let dir =
            std::env::temp_dir().join(format!("tenta-gate-fake-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let mut list = String::new();
        let mut digests = Vec::new();
        for k in S6_CYCLE {
            let file = format!("\u{FF}\u{D8}fake-photo-{k:02};").into_bytes();
            digests.push(sha256(&file));
            let digest: String = sha256(&file).iter().map(|b| format!("{b:02x}")).collect();
            let found = json_of(&fake_detections(k));
            std::fs::write(dir.join(format!("p{k:02}.jpg")), &file).expect("a photograph");
            std::fs::write(
                dir.join(format!("p{k:02}.json")),
                format!(
                    "{{\"detections\":{found},\"candidates\":{found},\"jpeg_sha256\":\"{digest}\"}}"
                ),
            )
            .expect("a reference");
            list.push_str(&format!("p{k:02}.jpg p{k:02}.json\n"));
        }
        std::fs::write(dir.join("cycle.txt"), list).expect("the list");
        std::fs::write(dir.join("bearer.txt"), "bearer\n").expect("the bearer file");
        (dir, digests)
    }

    /// **`gate --cycle` fails a server with MIGraphX's defect, and one with a wrong first answer
    /// after a switch** (evidence §1d), and passes a correct one, through the cell's checked
    /// outcome. In the cycle every request switches photographs, so the stale server answers each
    /// with the previous photograph's answer — consistently, so every photograph's answers agree
    /// with its first: only the reference check catches them (96 of 96 fail it). The production
    /// `cycle_cell` refuses the fake photographs (not the gate's), and a list in the natural order
    /// (face-free p01–p04 consecutive) is refused before any request. A connection that says nothing
    /// stands beside the first cycle and holds it up by nothing.
    ///
    /// **Mutation.** Delete `failing += …` in `cycle_run` (the stale cycle reads `correct`), its
    /// `cycle_order` call (the natural list runs), or the verdict check in `cycle_checked`. Serve the
    /// connections one after the other in `detection_server`: the first cycle waits its whole limit.
    #[test]
    fn the_correctness_cell_fails_a_server_that_answers_the_previous_photograph() {
        let (dir, fake) = fake_photographs("cycle");
        let list = dir.join("cycle.txt");
        let bearer = dir.join("bearer.txt");
        let model = Path::new("yunet.onnx");
        let run = |address: &str| {
            cycle_run("yunet", model, &list, address, &bearer, &fake).expect("the cycle ran")
        };
        let checked = |address: &str| cycle_checked("yunet", model, &list, address, &bearer, &fake);
        let healthy = detection_server(24, Defect::Healthy);
        let silent = std::net::TcpStream::connect(&healthy).expect("a silent connection");
        assert_eq!(run(&healthy), "correct");
        drop(silent);
        assert_eq!(
            run(&detection_server(24, Defect::Stale)),
            "error-answers-fail-reference"
        );
        assert_eq!(
            run(&detection_server(24, Defect::Wrong)),
            "error-answers-fail-reference"
        );
        assert!(checked(&detection_server(24, Defect::Healthy)).is_ok());
        for defect in [Defect::Stale, Defect::Wrong] {
            let refused = checked(&detection_server(24, defect)).expect_err("a failed cell");
            assert!(
                refused.to_string().contains("error-answers-fail-reference"),
                "{refused}"
            );
        }
        let production = cycle_cell(
            "yunet",
            model,
            &list,
            &detection_server(24, Defect::Healthy),
            &bearer,
        )
        .expect_err("fake photographs are not the gate's");
        assert!(
            production.to_string().contains("not one of the gate's"),
            "{production}"
        );
        // The same photographs in turn, p01-p04 consecutive, are refused before any request.
        let natural: String = (1..=24)
            .map(|k| format!("p{k:02}.jpg p{k:02}.json\n"))
            .collect();
        std::fs::write(dir.join("natural.txt"), natural).expect("a list");
        assert!(
            cycle_run(
                "yunet",
                model,
                &dir.join("natural.txt"),
                &detection_server(24, Defect::Healthy),
                &bearer,
                &fake,
            )
            .is_err()
        );
        std::fs::remove_dir_all(&dir).expect("the scratch directory");
    }

    /// The tests' collection rules: the same closed loop, 4 warm-up and 10 × 3 counted requests.
    const SHORT: Profile = Profile {
        warmup_inferences: 4,
        warmup: Duration::ZERO,
        trial_inferences: 3,
        trial: Duration::ZERO,
        counted_floor: 30,
    };

    /// **`gate --image` fails a server with MIGraphX's defect, or a wrong first answer, in its
    /// warm-up** (evidence §1d), through the cell's checked outcome: the server last answered
    /// another photograph, so this cell's first answers are wrong; every counted answer is right
    /// and agrees with the first. Only the warm-up's reference check catches it. A correct
    /// server's cell is no error.
    ///
    /// **Mutation.** Drop the reference check in `EarlyAnswers::report` (the cell is no error).
    #[test]
    fn a_cell_fails_a_server_whose_first_answers_after_a_switch_are_wrong() {
        let (dir, _) = fake_photographs("image");
        let run = |address: &str| {
            image_checked(
                &SHORT,
                "yunet",
                &dir.join("p05.jpg"),
                &dir.join("p05.json"),
                address,
                &dir.join("bearer.txt"),
                Path::new("yunet.onnx"),
            )
        };
        match run(&detection_server(24, Defect::Healthy)) {
            Ok(()) => {}
            Err(clean) => assert!(clean.to_string().contains("not-a-result-cv"), "{clean}"),
        }
        for defect in [Defect::Stale, Defect::Wrong] {
            let failed = run(&detection_server(24, defect)).expect_err("a failed cell");
            assert!(
                failed
                    .to_string()
                    .contains("error-warmup-answer-differs-from-reference"),
                "{failed}"
            );
        }
        std::fs::remove_dir_all(&dir).expect("the scratch directory");
    }

    /// The answer head admits a 200 tensor frame with its length and refuses anything else.
    #[test]
    fn an_answer_head_is_a_200_tensor_frame_with_a_length() {
        let good = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: 42\r\nConnection: close\r\n\r\n",
            tenta_serving::server::TENSOR_FRAME_MEDIA_TYPE
        );
        let frame = tenta_serving::server::TENSOR_FRAME_MEDIA_TYPE;
        assert_eq!(
            content_length(good.as_bytes(), frame).expect("admitted"),
            42
        );
        let refused = "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\n\
                       Content-Length: 2\r\n\r\n";
        assert!(content_length(refused.as_bytes(), "application/json").is_err());
        let json = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n";
        assert!(content_length(json.as_bytes(), frame).is_err());
        assert_eq!(
            content_length(json.as_bytes(), "application/json").expect("json"),
            2
        );
    }
}
