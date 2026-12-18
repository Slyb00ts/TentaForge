// =============================================================================
// File: speech_route_tests.rs
// Description: The speech route over a real listener with a fake model: the five formats, the bounds read before the body, the typed refusals and an unauthenticated ask.
// Example: cargo test -p tenta-serving speech_route
// =============================================================================

use super::*;
use crate::http::HttpLimits;
use crate::server::{Arrived, HttpServer};
use std::io::{Read, Write};

struct Echo {
    name: &'static str,
}

impl SpeechModel for Echo {
    fn model(&self) -> &str {
        self.name
    }

    fn transcribe(&mut self, request: &SpeechRequest<'_>) -> ServingResult<SpeechAnswer> {
        if request.audio.is_empty() {
            return Err(ServingRefusal::Speech {
                code: SpeechCode::AudioUnreadable,
            });
        }
        Ok(SpeechAnswer {
            content_type: request.format.content_type(),
            body: format!(
                "{}|{}|{:?}|{:?}",
                request.audio.len(),
                request.language.unwrap_or("-"),
                request.temperature,
                request.format
            ) + if request.task == tenta_whisper::Task::Translate {
                "|translate"
            } else {
                ""
            },
        })
    }
}

fn form(fields: &[(&str, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, content) in fields {
        body.extend_from_slice(b"--XyZ\r\n");
        if *name == "file" {
            body.extend_from_slice(
                b"Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
            );
        } else {
            body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            );
        }
        body.extend_from_slice(content);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"--XyZ--\r\n");
    body
}

/// Posts `body` and answers what the loop's side made of it: the status line, the head and the body.
fn post(bound: u64, declared: Option<u64>, body: Vec<u8>, auth: bool) -> (u16, String, String) {
    post_to("/v1/audio/transcriptions", bound, declared, body, auth)
}

fn post_to(
    target: &'static str,
    bound: u64,
    declared: Option<u64>,
    body: Vec<u8>,
    auth: bool,
) -> (u16, String, String) {
    let server = HttpServer::bound("127.0.0.1:0", HttpLimits::strict())
        .expect("a listener")
        .with_speech_uploads(bound);
    let address = server.address().expect("the address");
    let client = std::thread::spawn(move || {
        let mut stream = std::net::TcpStream::connect(address).expect("a client");
        let head = format!(
            "POST {target} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer abc\r\nContent-Type: multipart/form-data; boundary=XyZ\r\nContent-Length: {}\r\n\r\n",
            declared.unwrap_or(body.len() as u64)
        );
        stream.write_all(head.as_bytes()).expect("head");
        drop(stream.write_all(&body));
        let mut answer = String::new();
        drop(stream.read_to_string(&mut answer));
        answer
    });
    let clock = crate::fixture::clock();
    let mut models = [Echo {
        name: "whisper-base",
    }];
    if let Ok(Some(Arrived::Speech(ask))) = server.accept_and_read(&clock) {
        let auth = if auth {
            Ok(())
        } else {
            Err(ServingRefusal::CredentialRefused)
        };
        let mut refs: Vec<&mut dyn SpeechModel> = models
            .iter_mut()
            .map(|m| m as &mut dyn SpeechModel)
            .collect();
        drop(HttpServer::serve_speech(ask, auth, &mut refs));
    }
    let answer = client.join().expect("the client");
    let status = answer
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    let (head, text) = answer.split_once("\r\n\r\n").unwrap_or((&answer, ""));
    (status, head.to_owned(), text.to_owned())
}

#[test]
fn a_transcription_form_is_answered_in_the_format_it_names() {
    for (format, media, shape) in [
        ("json", "application/json", "Json"),
        ("text", "text/plain", "Text"),
        ("verbose_json", "application/json", "VerboseJson"),
        ("srt", "text/plain", "Srt"),
        ("vtt", "text/vtt", "Vtt"),
    ] {
        let body = form(&[
            ("model", b"whisper-base"),
            ("file", b"RIFFxxxx"),
            ("language", b"pl"),
            ("temperature", b"0.2"),
            ("response_format", format.as_bytes()),
        ]);
        let (status, head, text) = post(1 << 20, None, body, true);
        assert_eq!(status, 200, "{format}: {head}");
        assert!(
            head.to_ascii_lowercase().contains(media),
            "{format}: {head}"
        );
        assert_eq!(text, format!("8|pl|Some(0.2)|{shape}"));
    }
}

#[test]
fn the_refusals_are_typed_and_come_before_any_decode() {
    let ok = |extra: &[(&'static str, &'static [u8])]| {
        let mut fields: Vec<(&str, &[u8])> =
            vec![("model", b"whisper-base"), ("file", b"RIFFxxxx")];
        fields.extend_from_slice(extra);
        form(&fields)
    };
    // A model no speech model holds.
    let other = form(&[("model", b"chat-7b"), ("file", b"RIFFxxxx")]);
    let (status, _head, text) = post(1 << 20, None, other, true);
    assert_eq!(status, 400);
    assert!(text.contains("\"code\":\"model_not_speech\""), "{text}");
    // A language and a format the route does not know.
    let (status, _head, text) = post(1 << 20, None, ok(&[("language", b"zz")]), true);
    assert_eq!((status, text.contains("language_unknown")), (400, true));
    let (status, _head, text) = post(1 << 20, None, ok(&[("response_format", b"mpeg")]), true);
    assert_eq!(
        (status, text.contains("response_format_unknown")),
        (400, true)
    );
    // The model's own refusal of the input.
    let empty = form(&[("model", b"whisper-base"), ("file", b"")]);
    let (status, _head, text) = post(1 << 20, None, empty, true);
    assert_eq!((status, text.contains("audio_unreadable")), (415, true));
    // An unauthenticated ask is refused before the form is opened.
    let (status, _head, text) = post(1 << 20, None, ok(&[]), false);
    assert_eq!(status, 401, "{text}");
}

#[test]
fn an_upload_past_the_bound_is_refused_from_its_declared_length() {
    // 4 KiB bound, 1 MiB declared and none of it sent: the refusal cannot have read the body.
    let (status, _head, _text) = post(4096, Some(1 << 20), Vec::new(), true);
    assert_eq!(status, 413);
}

#[test]
fn the_translations_route_runs_the_same_loop_with_the_translate_task() {
    let body = form(&[("model", b"whisper-base"), ("file", b"RIFFxxxx")]);
    let (status, _head, text) =
        post_to("/v1/audio/translations", 1 << 20, None, body.clone(), true);
    assert_eq!((status, text.as_str()), (200, "8|-|None|Json|translate"));
    let (status, _head, text) = post(1 << 20, None, body, true);
    assert_eq!((status, text.as_str()), (200, "8|-|None|Json"));
}

struct Tone;

impl SpeechModel for Tone {
    fn model(&self) -> &str {
        "tone"
    }

    fn transcribe(&mut self, _request: &SpeechRequest<'_>) -> ServingResult<SpeechAnswer> {
        Err(ServingRefusal::Speech {
            code: SpeechCode::ModelNotSpeech,
        })
    }

    fn synthesize(&mut self, request: &VoiceRequest<'_>) -> ServingResult<VoiceAnswer> {
        Ok(VoiceAnswer {
            content_type: if request.raw_pcm {
                "audio/pcm"
            } else {
                "audio/wav"
            },
            body: format!(
                "{:?}|{:?}|{:?}",
                request.input, request.phonemes, request.speed
            )
            .into_bytes(),
            license: None,
            seed: None,
            audio_millis: None,
        })
    }
}

fn voice(body: &str) -> ServingResult<VoiceAnswer> {
    answer_voice(body.as_bytes(), &mut [&mut Tone as &mut dyn SpeechModel])
}

fn voice_code(body: &str) -> Option<SpeechCode> {
    match voice(body) {
        Err(ServingRefusal::Speech { code }) => Some(code),
        _ => None,
    }
}

#[test]
fn a_voice_request_reaches_the_model_with_its_fields() {
    let answer = voice(r#"{"model":"tone","phonemes":"abc","speed":1.5,"response_format":"pcm"}"#)
        .expect("answered");
    assert_eq!(answer.content_type, "audio/pcm");
    assert_eq!(answer.body, b"None|Some(\"abc\")|Some(1.5)");
}

#[test]
fn a_voice_request_is_refused_with_a_typed_code() {
    assert_eq!(
        voice_code(r#"{"model":"tone"}"#),
        Some(SpeechCode::InputInvalid)
    );
    assert_eq!(
        voice_code(r#"{"phonemes":"a"}"#),
        Some(SpeechCode::InputInvalid)
    );
    assert_eq!(
        voice_code(r#"{"model":"tone","input":"a","response_format":"mp3"}"#),
        Some(SpeechCode::ResponseFormatUnknown)
    );
    assert_eq!(
        voice_code(r#"{"model":"other","input":"a"}"#),
        Some(SpeechCode::ModelNotSpeech)
    );
    assert_eq!(
        answer_voice(&[0xff, 0xfe], &mut []).err().map(|_| ()),
        Some(())
    );
}

/// A voice that reads text itself (a Supertonic voice): it gets the input as it came, no phonemes, and the `seed`, `voice` and `steps` fields.
struct Reader;

impl SpeechModel for Reader {
    fn model(&self) -> &str {
        "reader"
    }

    fn reads_text(&self) -> bool {
        true
    }

    fn transcribe(&mut self, _request: &SpeechRequest<'_>) -> ServingResult<SpeechAnswer> {
        Err(ServingRefusal::Speech {
            code: SpeechCode::ModelNotSpeech,
        })
    }

    fn synthesize(&mut self, request: &VoiceRequest<'_>) -> ServingResult<VoiceAnswer> {
        Ok(VoiceAnswer {
            content_type: "audio/wav",
            body: format!(
                "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}",
                request.input,
                request.phonemes,
                request.speed,
                request.seed,
                request.voice,
                request.steps,
                request.language
            )
            .into_bytes(),
            license: None,
            seed: None,
            audio_millis: None,
        })
    }
}

#[test]
fn a_voice_that_reads_text_gets_the_text_and_the_extra_fields() {
    let answer = answer_voice(
        br#"{"model":"reader","input":"Hello there.","voice":"F1","seed":7,"steps":8,"speed":1.2,"language":"pl"}"#,
        &mut [&mut Reader as &mut dyn SpeechModel],
    )
    .expect("answered");
    assert_eq!(
        answer.body,
        b"Some(\"Hello there.\")|None|Some(1.2)|Some(7)|Some(\"F1\")|Some(8)|Some(\"pl\")"
    );
    // phonemes are not its alphabet: a request with only phonemes is the client's input refused
    let refused = answer_voice(
        br#"{"model":"reader","phonemes":"abc"}"#,
        &mut [&mut Reader as &mut dyn SpeechModel],
    );
    assert!(matches!(
        refused,
        Err(ServingRefusal::Speech {
            code: SpeechCode::InputInvalid
        })
    ));
}

#[test]
fn a_voice_body_is_read_into_the_model_it_names_and_an_owned_request() {
    let (index, request) = read_voice_text(
        br#"{"model":"reader","input":"Hello there.","voice":"F1","seed":7,"steps":8,"speed":1.2,"language":"pl","response_format":"pcm"}"#,
        &["other", "reader"],
    )
    .expect("read");
    assert_eq!(index, 1);
    assert_eq!(request.input, "Hello there.");
    assert_eq!(
        (request.seed, request.steps, request.speed, request.raw_pcm),
        (Some(7), Some(8), Some(1.2), true)
    );
    assert_eq!(request.voice.as_deref(), Some("F1"));
    assert_eq!(request.language.as_deref(), Some("pl"));
    assert!(!request.stream);
    let streamed = |body: &[u8]| read_voice_text(body, &["reader"]).expect("read").1.stream;
    assert!(streamed(
        br#"{"model":"reader","input":"a","stream": true}"#
    ));
    assert!(!streamed(
        br#"{"model":"reader","input":"a","stream":false}"#
    ));
    assert!(!streamed(
        br#"{"model":"reader","input":"a","stream_format":"audio"}"#
    ));
    // a reference recording: base64 or a data: URL of it, decoded; anything else refused
    let reference = |body: &[u8]| read_voice_text(body, &["reader"]).map(|read| read.1.reference);
    assert_eq!(request.reference, None);
    assert_eq!(
        reference(br#"{"model":"reader","input":"a","reference_audio":"UklGRg=="}"#).expect("read"),
        Some(b"RIFF".to_vec())
    );
    assert_eq!(
        reference(
            br#"{"model":"reader","input":"a","reference_audio":"data:audio/wav;base64,UklGRg=="}"#
        )
        .expect("read"),
        Some(b"RIFF".to_vec())
    );
    assert!(matches!(
        reference(br#"{"model":"reader","input":"a","reference_audio":"not base64!"}"#),
        Err(ServingRefusal::Speech {
            code: SpeechCode::InputInvalid
        })
    ));
    // the owned request is the borrowed one `answer_voice` hands a voice that reads text
    let answer = Reader.synthesize(&request.borrowed()).expect("spoken");
    assert_eq!(
        answer.body,
        b"Some(\"Hello there.\")|None|Some(1.2)|Some(7)|Some(\"F1\")|Some(8)|Some(\"pl\")"
    );
    let refuse = |body: &[u8]| match read_voice_text(body, &["reader"]) {
        Err(ServingRefusal::Speech { code }) => Some(code),
        _ => None,
    };
    assert_eq!(
        refuse(br#"{"model":"other","input":"a"}"#),
        Some(SpeechCode::ModelNotSpeech)
    );
    assert_eq!(
        refuse(br#"{"model":"reader"}"#),
        Some(SpeechCode::InputInvalid)
    );
    assert_eq!(
        refuse(br#"{"model":"reader","input":"a","response_format":"mp3"}"#),
        Some(SpeechCode::ResponseFormatUnknown)
    );
    assert_eq!(refuse(&[0xff, 0xfe]), Some(SpeechCode::InputInvalid));
}

#[test]
fn the_default_stream_speaks_requests_one_after_another_in_arrival_order() {
    let mut inbox: Vec<(OwnedVoiceRequest, usize)> = ["one", "two", "three"]
        .iter()
        .enumerate()
        .map(|(tag, text)| {
            (
                OwnedVoiceRequest {
                    input: (*text).to_owned(),
                    speed: None,
                    raw_pcm: false,
                    seed: Some(tag as u64),
                    voice: None,
                    language: None,
                    steps: None,
                    phonemes: None,
                    reference: None,
                    stream: false,
                },
                tag + 10,
            )
        })
        .collect();
    inbox.reverse();
    let mut answered: Vec<(usize, Vec<u8>)> = Vec::new();
    Reader
        .synthesize_stream(&mut |_block| inbox.pop(), &mut |tag, answer| {
            answered.push((tag, answer.expect("spoken").body))
        })
        .expect("streamed");
    assert_eq!(
        answered.iter().map(|(tag, _)| *tag).collect::<Vec<_>>(),
        vec![10, 11, 12]
    );
    assert!(answered[1].1.starts_with(b"Some(\"two\")"));
}
