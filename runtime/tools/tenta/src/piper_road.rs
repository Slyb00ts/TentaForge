// =============================================================================
// File: piper_road.rs
// Description: The road a Piper voice takes: `tenta serve --model voice=<voice>.onnx` answers /v1/audio/speech with a WAVE file or raw PCM, the voice resident on the Apple GPU.
// Example: tenta serve --model ljspeech=en_US-ljspeech-medium.onnx
// =============================================================================

//! **A voice is neither a text model nor a graph**: it has no prompt, no window and no sampler. It
//! is an ONNX file *with* a `<file>.onnx.json` beside it (the phoneme alphabet and the default
//! scales), which is what tells it from a graph model. The file is made one resident `piper-vits`
//! artifact (`tenta_serving::piper_artifact`), written through the model-load words of the chosen
//! backend, sealed, and spoken through ABI 35 group 34 (`get_voice`, `synthesize`) behind the same
//! speech route (`SpeechModel::synthesize`) the transcription road serves. A backend that does not
//! compute the profile refuses the load by name.
//!
//! The request names text (`input`, phonemized by the host per the voice's language) or phonemes
//! (`phonemes`, the voice's own alphabet).

use std::io;
use std::path::Path;
use std::time::Instant;

use tenta_serving::piper_artifact::voice_artifact_from_path;
use tenta_serving::plugin::SynthesisInput;
use tenta_serving::voice_model::VoiceSpeechModel;
use tenta_serving::{ServingRefusal, SpeechModel};

use crate::{Arguments, Command, DEFAULT_BIND, plugin_session, serve};

fn config_path(path: &Path) -> std::path::PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".json");
    std::path::PathBuf::from(name)
}

/// **Whether `path` is a Piper voice**: an `.onnx` file with its `.onnx.json` beside it naming a
/// `phoneme_id_map`.
pub(crate) fn is_piper_voice(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("onnx"))
        && std::fs::read_to_string(config_path(path))
            .is_ok_and(|text| text.contains("\"phoneme_id_map\""))
}

/// **The voice's speaker over the plugin session**: one request a call through `synthesize`, and several through `synthesize_rows` where the backend declares it
/// (ABI 43), so the requests waiting when the plugin thread is free are spoken side by side.
struct PluginSpeaker<'a> {
    session: &'a plugin_session::PluginSession,
}

impl PluginSpeaker<'_> {
    fn refused(error: &io::Error) -> ServingRefusal {
        speech_refusal(error)
    }
}

/// **What a refused voice request is answered** (the review of Spark's Piper slice, 2026-11-19), from what
/// `plugin_session::speech_verdict` decided and carried as `plugin_session::SpeechRefused`: the device having no room
/// for it now is [`ServingRefusal::SpeechBusy`], `429` with `Retry-After: 1` and the backend's sentence, as a text
/// request the pool has no blocks for is answered; the request at fault, as the backend read it, is
/// [`ServingRefusal::SpeechRequestRefused`], `400` with its sentence; every other refusal is the executor's, `500`.
/// While no backend's row is on, every refusal is the executor's.
fn speech_refusal(error: &io::Error) -> ServingRefusal {
    use plugin_session::SpeechKind as Kind;
    let typed = error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<plugin_session::SpeechRefused>());
    match typed {
        Some(refused) if refused.kind == Kind::NoRoom => ServingRefusal::SpeechBusy {
            reason: refused.text.clone(),
        },
        Some(refused) if refused.kind == Kind::RequestAtFault => {
            ServingRefusal::SpeechRequestRefused {
                reason: refused.text.clone(),
            }
        }
        _ => ServingRefusal::ExecutorRefused {
            subject: "a voice request",
            reason: error.to_string(),
        },
    }
}

impl tenta_serving::voice_model::Speak for PluginSpeaker<'_> {
    fn speak(
        &mut self,
        input: &SynthesisInput<'_>,
        samples: &mut [f32],
    ) -> Result<u64, ServingRefusal> {
        self.session
            .speak(input, samples)
            .map_err(|error| Self::refused(&error))
    }

    fn rows(&self) -> usize {
        self.session.voice_rows()
    }

    fn speak_rows(
        &mut self,
        inputs: &[SynthesisInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> Result<Vec<tenta_serving::plugin::SynthesisAnswerRepr>, ServingRefusal> {
        self.session
            .speak_rows(inputs, destinations)
            .map_err(|error| Self::refused(&error))
    }
}

fn refusal(message: impl std::fmt::Display) -> io::Error {
    io::Error::other(message.to_string())
}

/// **`serve` over one Piper voice.**
pub(crate) fn execute_piper(
    arguments: &Arguments,
    opening: &mut plugin_session::OriginalPluginHostOpening,
) -> io::Result<()> {
    let [declared] = arguments.models.as_slice() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a voice is served alone: one `--model` that is a Piper `.onnx` with its `.onnx.json`",
        ));
    };
    if arguments.command != Command::Serve
        && !(arguments.command == Command::Run && arguments.speech.is_some())
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a voice is served by `serve` and spoken once by `run --speech <text> --out <file>`",
        ));
    }
    let started = Instant::now();
    let artifact = voice_artifact_from_path(&declared.path).map_err(refusal)?;
    let host = plugin_session::PluginHost::opened_on(opening, arguments.backend)?;
    host.admit_model_roads()?;
    let session = host.load_voice(&artifact)?;
    let info = session.voice_info()?;
    println!(
        "tenta piper model={} path={} backend={} load_ms={} sample_rate={}",
        declared.name,
        declared.path.display(),
        arguments.backend.as_str(),
        started.elapsed().as_millis(),
        info.sample_rate
    );
    let mut model = VoiceSpeechModel::new(
        &declared.name,
        artifact.voice().map_err(refusal)?,
        info,
        PluginSpeaker { session: &session },
    );
    if arguments.command == Command::Run {
        return serve::speak_once(arguments, &mut model);
    }
    let address = arguments.bind.as_deref().unwrap_or(DEFAULT_BIND);
    let server = tenta_serving::HttpServer::bound(address, tenta_serving::HttpLimits::strict())
        .map_err(serve::refusal_as_io)?
        .with_speech_uploads(tenta_serving::DEFAULT_SPEECH_UPLOAD_BYTES);
    let mut front = serve::GraphFront::over(Vec::new(), 1)?;
    println!(
        "tenta serve address={} routes=\"{} {}\" entry=tenta-serving::ServingEntry::check_credential \
         composition=voice models=1 requests={}",
        server.address().map_err(serve::refusal_as_io)?,
        tenta_serving::SPEECH_ROUTE.0,
        tenta_serving::SPEECH_ROUTE.1,
        if arguments.requests == 0 {
            "until-killed".to_owned()
        } else {
            arguments.requests.to_string()
        },
    );
    println!(
        "tenta serve credential={} note=process-local-bearer-printed-because-this-binary-has-no-identity-provider",
        front.operator().material()
    );
    let (mut served, mut refused) = (0_usize, 0_usize);
    let mut models: [&mut dyn SpeechModel; 1] = [&mut model];
    front
        .serve_speaking(&server, &mut models, arguments.requests, &mut |result| {
            let sequence = served + refused + 1;
            match result {
                Ok(()) => {
                    served += 1;
                    println!("tenta serve request={sequence} status=200 route=speech");
                }
                Err(refusal) => {
                    refused += 1;
                    println!(
                        "tenta serve request={sequence} status={} refusal={} detail={:?}",
                        refusal.http_status(),
                        refusal.public_reason(),
                        refusal.to_string()
                    );
                }
            }
        })
        .map_err(serve::refusal_as_io)?;
    println!("tenta serve served={served} refused={refused}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A voice request the device has no room for now is told to come back, with the backend's sentence; any other
    /// refusal is the executor's** (the review of Spark's Piper slice: a bare `500`, no `Retry-After`, no sentence).
    ///
    /// **Mutation.** Map every refusal to `ExecutorRefused`, or every `BUSY` to `SpeechBusy`: an assertion fails.
    #[test]
    fn a_voice_request_with_no_room_now_is_told_to_come_back() {
        let sentence = "speaking a request: the plugin refused synthesize with status BUSY (reason memory: the card \
                        has no room for it)";
        let typed = |kind, text: &str| {
            io::Error::other(plugin_session::SpeechRefused {
                kind,
                text: text.to_owned(),
            })
        };
        let no_room = speech_refusal(&typed(plugin_session::SpeechKind::NoRoom, sentence));
        // the request at fault, as the backend read it: 400 with its record, never retried
        let fault = "speaking a request: the plugin refused synthesize with status INVALID (reason other: \
                     voice_request_past_the_working_set: the request's frames need 9 working bytes and the voice's \
                     working set is 8 bytes: no retry serves it)";
        let at_fault = speech_refusal(&typed(plugin_session::SpeechKind::RequestAtFault, fault));
        assert!(
            matches!(&at_fault, ServingRefusal::SpeechRequestRefused { reason } if reason == fault),
            "{at_fault:?}"
        );
        assert_eq!(
            (at_fault.http_status(), at_fault.retry_after_seconds()),
            (400, None)
        );
        assert!(at_fault.plugin_reason_message().is_some_and(|message| {
            message.starts_with("the voice refused the request (reason other: ")
                && message.ends_with(": no retry serves it)")
        }),);
        assert!(
            matches!(&no_room, ServingRefusal::SpeechBusy { reason } if reason == sentence),
            "{no_room:?}"
        );
        assert_eq!(
            (no_room.http_status(), no_room.retry_after_seconds()),
            (429, Some(1))
        );
        assert!(
            no_room
                .to_string()
                .ends_with("the card has no room for it)")
        );
        // the client is told the backend's record, not the host's sentence around it
        assert_eq!(
            no_room.plugin_reason_message().as_deref(),
            Some(
                "the voice has no room for the request now; retry (reason memory: the card has no room for it)"
            )
        );
        // a refusal that carries no verdict: the executor's
        for other in [
            io::Error::other("speaking a request: the plugin refused synthesize with status BUSY"),
            io::Error::other(
                "speaking a request: the plugin refused synthesize with status INVALID",
            ),
        ] {
            let refused = speech_refusal(&other);
            assert!(
                matches!(refused, ServingRefusal::ExecutorRefused { .. }),
                "{refused:?}"
            );
            assert_eq!(refused.retry_after_seconds(), None);
        }
    }
}
