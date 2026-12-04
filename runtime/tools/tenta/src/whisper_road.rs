// =============================================================================
// File: whisper_road.rs
// Description: The road a Whisper GGML model takes: `tenta serve --model name=<ggml>` answers /v1/audio/transcriptions and `tenta run --model <ggml> --audio <file>` prints one transcription, over the one resident load path.
// Example: tenta serve --model whisper=ggml-base.bin
// =============================================================================

//! **A speech model is neither a text model nor a graph**: it has no prompt, no window and no
//! sampler of the text composition, so it takes its own road, chosen by the file's magic as a graph
//! is by its name. The file is read by the original GGML reader into one resident artifact
//! (`tenta_serving::whisper_artifact`), written through the model-load words of the chosen backend,
//! sealed, and stepped through the ordinary adapter executor on one seat; the loops that decide
//! tokens are `tenta-whisper`'s, driven by `tenta_serving::speech_model`.

use std::cell::RefCell;
use std::io::{self, Read as _};
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use tenta_serving::speech_model::ExecutorSpeechModel;
use tenta_serving::whisper_artifact::artifact_from_path;
use tenta_serving::{SpeechModel, SpeechRequest, SpeechTask, TranscriptionFormat};

use crate::{Arguments, Command, DEFAULT_BIND, plugin_session, serve};

/// The first four bytes of a GGML file, `ggml` as a little-endian word.
const GGML_MAGIC: [u8; 4] = *b"lmgg";

/// **Whether `path` is a GGML file**: the magic names the road; the reader admits the content, and
/// a GGML file that is not a Whisper model is refused there.
pub(crate) fn is_whisper_model(path: &Path) -> bool {
    let mut magic = [0_u8; 4];
    std::fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .is_ok()
        && magic == GGML_MAGIC
}

fn refusal(message: impl std::fmt::Display) -> io::Error {
    io::Error::other(message.to_string())
}

/// **`serve` and `run --audio` over one Whisper model.**
pub(crate) fn execute_whisper(
    arguments: &Arguments,
    opening: &mut plugin_session::OriginalPluginHostOpening,
) -> io::Result<()> {
    let [declared] = arguments.models.as_slice() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a speech model is served alone: one `--model` that is a Whisper GGML file",
        ));
    };
    match arguments.command {
        Command::Serve => {}
        Command::Run if arguments.audio.is_some() => {}
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a speech model is served by `serve` and run by `run --audio <file>`",
            ));
        }
    }
    let started = Instant::now();
    let (artifact, file) = artifact_from_path(&declared.path).map_err(refusal)?;
    let read_ms = started.elapsed().as_millis();
    let speech = artifact
        .metadata
        .speech
        .as_ref()
        .ok_or_else(|| refusal("the artifact carries no speech block"))?;
    let (bins, vocabulary, entries) = (
        speech.mel_bins,
        artifact.metadata.shape.vocabulary,
        speech.vocabulary_entries.clone(),
    );
    let host = plugin_session::PluginHost::opened_on(opening, arguments.backend)?;
    host.admit_model_roads()?;
    let opened_ms = started.elapsed().as_millis();
    // **Requests transcribed at once** (TF-P02-081): only a backend that batches the decoder rows
    // of several seats (AMD, NVIDIA, Apple) is given more than one, and the cross
    // regions of all seats must stay within the addressing the programs use (AMD 4 GiB of byte
    // offsets, NVIDIA 8 GiB: its cross kernels index 2^32 half-precision elements). The count is a
    // fixed policy, `whisper_seats`, and then what the card holds under `--vram`
    // ([`fit_under_the_ceiling`]).
    let seats = if arguments.command == Command::Serve
        && matches!(arguments.backend.as_str(), "amd" | "nvidia" | "apple-gpu")
    {
        let backend = arguments.backend.as_str();
        let card = (backend == "nvidia")
            .then(crate::backend::nvidia_compute_capability)
            .flatten();
        let most = whisper_seats(backend, card, speech.seat_bytes().0);
        fit_under_the_ceiling(arguments, &host, &artifact, most)?
    } else {
        1
    };
    let session = host.load_whisper(&artifact, &file, seats)?;
    if tenta_serving::speech_model::whisper_timing_on() {
        eprintln!(
            "tenta whisper load read_ms={read_ms} opened_ms={opened_ms} loaded_ms={}",
            started.elapsed().as_millis()
        );
    }
    let windows = match arguments.speech_windows.as_deref() {
        None => tenta_serving::speech_model::Windows::default(),
        Some(word) => tenta_serving::speech_model::Windows::parse(word).ok_or_else(|| {
            refusal(format!(
                "--speech-windows {word} is not independent or sequential"
            ))
        })?,
    };
    println!(
        "tenta whisper model={} path={} backend={} load_ms={} bins={bins} vocabulary={vocabulary} windows={}",
        declared.name,
        declared.path.display(),
        arguments.backend.as_str(),
        started.elapsed().as_millis(),
        windows.as_str()
    );
    drop(file);
    let (executor, _kept) =
        serve::diagnostic_executor(session, seats, artifact.pinned_versions().map_err(refusal)?)?;
    let shared: tenta_serving::SharedExecutor = Rc::new(RefCell::new(executor));
    let mut model = ExecutorSpeechModel::new(
        &declared.name,
        shared,
        entries,
        bins,
        vocabulary,
        seats as usize,
        windows,
    )
    .map_err(refusal)?;
    if arguments.command == Command::Run {
        let path = arguments.audio.as_ref().ok_or_else(|| refusal("--audio"))?;
        return run_audio(&mut model, path);
    }
    serve_speech(arguments, &mut model)
}

/// **What a Whisper server's seats are fitted from** ([`fitted_whisper_seats`]): the room the card leaves this server
/// under `--vram` (its free memory under the ceiling, less the driver's headroom), the weights on the card, the working
/// set charged at `most` seats, and what one seat holds past it (its cross region and its self cache).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WhisperFit {
    room: u64,
    weights: u64,
    working_set: u64,
    cross: u64,
    self_cache: u64,
}

/// **The seats a Whisper server is cut with under the ceiling** (the coordinator's item of 2026-11-18: the speech road did
/// no placement): as many seats as the room holds past the weights and the working set, a seat its cross region and self
/// cache, at most `most` (the batching and addressing cap, [`whisper_seats`]); `None` where not one seat fits.
fn fitted_whisper_seats(fit: WhisperFit, most: u32) -> Option<u32> {
    let seat = fit.cross.saturating_add(fit.self_cache).max(1);
    let left = fit
        .room
        .checked_sub(fit.weights)?
        .checked_sub(fit.working_set)?;
    let fits = left / seat;
    (fits > 0).then(|| u32::try_from(fits).unwrap_or(u32::MAX).min(most))
}

/// **A Whisper server's seats, fitted under `--vram` like every other road**: the ceiling held over the card's reading,
/// the pricing word asked beside the model's manifest and resident metadata at `most` seats (ABI 57 and 58: its working
/// set and the weights it uploads; the manifest's arena and no working set where it answers nothing), and the seats
/// [`fitted_whisper_seats`] leaves, printed as `tenta whisper fit seats=<n> most=<cap> room=.. weights=.. working_set=..
/// working_set_answered=yes|no cross=.. self_cache=.. seat_bytes=..`. Not one seat that fits refuses the start by name.
fn fit_under_the_ceiling(
    arguments: &Arguments,
    host: &plugin_session::PluginHost,
    artifact: &tenta_serving::whisper_artifact::WhisperArtifact,
    most: u32,
) -> io::Result<u32> {
    host.hold_under(crate::memory_ceiling::MemoryCeiling::device(arguments.vram));
    let encodings = crate::backend::declared_cache_encodings(arguments.backend)?;
    let reports = host.placement_reports_on(host.loading_card(), &[], encodings)?;
    let working = host.whisper_working_set(artifact, most)?;
    let speech = artifact
        .metadata
        .speech
        .as_ref()
        .ok_or_else(|| refusal("the artifact carries no speech block"))?;
    let (cross, self_cache) = speech.seat_bytes();
    let arena = artifact
        .manifest
        .spans
        .iter()
        .fold(0_u64, |sum, span| sum.saturating_add(span.length));
    let fit = WhisperFit {
        room: reports
            .capabilities
            .device_free
            .saturating_sub(reports.capabilities.driver_headroom),
        weights: working.as_ref().map_or(arena, |working| {
            crate::backend::weights_on_card_beside(arena, working)
        }),
        working_set: working.as_ref().map_or(0, |working| {
            tenta_serving::placement::charged_working_set(
                working,
                reports.capabilities.allocation_granule,
            )
        }),
        cross,
        self_cache,
    };
    let seats = fitted_whisper_seats(fit, most).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "the speech model does not fit the card under the ceiling: {} bytes of room, its weights {} and its \
                 working set {} leave less than one seat's {} (cross region {cross}, self cache {self_cache})",
                fit.room,
                fit.weights,
                fit.working_set,
                cross.saturating_add(self_cache)
            ),
        )
    })?;
    println!(
        "tenta whisper fit seats={seats} most={most} room={} weights={} working_set={} working_set_answered={} \
         cross={cross} self_cache={self_cache} seat_bytes={}",
        fit.room,
        fit.weights,
        fit.working_set,
        if working.is_some() { "yes" } else { "no" },
        cross.saturating_add(self_cache)
    );
    Ok(seats)
}

/// `run --audio`: one file, its text on standard output, and the real-time factor on a line of its own.
fn run_audio(model: &mut ExecutorSpeechModel, path: &Path) -> io::Result<()> {
    let audio = std::fs::read(path)?;
    let started = Instant::now();
    let answer = model
        .transcribe(&SpeechRequest {
            audio: &audio,
            language: None,
            prompt: None,
            temperature: None,
            format: TranscriptionFormat::Text,
            task: SpeechTask::Transcribe,
        })
        .map_err(refusal)?;
    println!("{}", answer.body.trim_end());
    println!(
        "tenta whisper transcribed audio={} wall_ms={}",
        path.display(),
        started.elapsed().as_millis()
    );
    Ok(())
}

/// `serve`: the socket, the credential and the loop.
fn serve_speech(arguments: &Arguments, model: &mut ExecutorSpeechModel) -> io::Result<()> {
    let address = arguments.bind.as_deref().unwrap_or(DEFAULT_BIND);
    let server = tenta_serving::HttpServer::bound(address, tenta_serving::HttpLimits::strict())
        .map_err(serve::refusal_as_io)?
        .with_speech_uploads(tenta_serving::DEFAULT_SPEECH_UPLOAD_BYTES);
    let mut front = serve::GraphFront::over(Vec::new(), 1)?;
    println!(
        "tenta serve address={} routes=\"{} {},{} {},GET /v1/models\" entry=tenta-serving::ServingEntry::check_credential \
         composition=speech models=1 max_upload_bytes={} requests={}",
        server.address().map_err(serve::refusal_as_io)?,
        tenta_serving::TRANSCRIPTIONS_ROUTE.0,
        tenta_serving::TRANSCRIPTIONS_ROUTE.1,
        tenta_serving::TRANSLATIONS_ROUTE.0,
        tenta_serving::TRANSLATIONS_ROUTE.1,
        tenta_serving::DEFAULT_SPEECH_UPLOAD_BYTES,
        if arguments.requests == 0 {
            "until-killed".to_owned()
        } else {
            arguments.requests.to_string()
        },
    );
    println!(
        "{}",
        crate::serve::credential_line(front.operator().material())
    );
    println!("tenta serve ready warm_ups=none");
    let (mut served, mut refused) = (0_usize, 0_usize);
    let mut models: [&mut dyn SpeechModel; 1] = [model];
    front
        .serve_speaking(&server, &mut models, arguments.requests, &mut |result| {
            let sequence = served + refused + 1;
            match result {
                Ok(()) => {
                    served += 1;
                    println!("tenta serve request={sequence} status=200 route=transcriptions");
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

/// The requests a batching speech backend transcribes at once, a measured constant per backend (a scheduling choice,
/// never a numerics switch and never an environment variable). Each row names the ladder that chose it.
/// **AMD R9700: 4.** Summed aggregate over the 18 cells against whisper.cpp at 2, 4, 8, 16 and 32 in flight: 6322, 7044,
/// 7720, 7990 and 8259 with 18, 18, 17, 17 and 17 cells won; 4 is the largest value that wins every cell on all three
/// metrics, at -9 to -14 % aggregate at 8 clients and -20 to -30 % at 32 clients against the earlier 32 seats, for a better
/// median (`evidence/TF-P02-104/amd-whisper-cells-rerun-20261105.md`).
/// **NVIDIA GB10 (sm_121a, compute capability 12.x): 32**, a row keyed by target, since a long recording's pieces take
/// seats (ADR-0060 amendment of 2026-11-30): eight clients of a two-minute file are forty pieces. Against 8, alternated,
/// two passes: small on the two-minute file at eight clients 299.0-300.1 -> 368.6-370.9 audio seconds a second (16
/// seats: 348.9-351.4), its median request 3.09-3.11 -> 2.32-2.33 s, against faster-whisper's batched pipeline at 296.1;
/// large-v3-turbo 246.1-247.1 -> 302.9-303.6; one client and an 11 s clip at eight clients unchanged; every text the
/// same bytes; the card holds 1.72 GB (small) and 0.96 GB (large-v3-turbo) more of its unified memory at the seal
/// (`evidence/TF-P02-104/gb10-whisper-thirty-two-seats-20261204.md`). It was 8 from 4
/// (`evidence/TF-P02-104/gb10-whisper-independent-windows-20261130.md`, section 3).
/// **NVIDIA sm_86 (the 3090, compute capability 8.6): 8**, on its own cells against 4, alternated, with the pieces in
/// flight: large-v3-turbo on the two-minute file 206.5 -> 235.8 audio seconds a second at one client and 244.8 -> 287.2
/// at eight, small 234.7 -> 295.7 and 308.1 -> 396.6, an 11 s clip at eight clients 167.4 -> 172.1 and 363.3 -> 427.5.
/// On the long file one client's request is 13 to 21 % shorter and the 95th percentile at eight clients 14 to 23 %
/// shorter; the median request at eight clients is 10 to 29 % longer in every cell, the price of serving all eight at
/// once, beside 152 and 266 MiB more on the card (`evidence/TF-P02-104/sm86-whisper-eight-seats-20261130.md`). sm_89
/// keeps 4 until that card measures its own cells. Every other backend keeps 4 until its own ladder.
/// `card` is the NVIDIA card's compute capability, where the backend is NVIDIA's and the driver names one.
fn seats_in_flight(backend: &str, card: Option<(u32, u32)>) -> u64 {
    match (backend, card) {
        ("nvidia", Some((12, _))) => 32,
        ("nvidia", Some((8, 6))) => 8,
        _ => 4,
    }
}

/// **Requests in flight in the speech decoder: at most [`seats_in_flight`] (4, the 32 of the GB10 or the 8 of
/// sm_86)**, fewer where the cross regions would not fit the backend's addressing. A fixed rule, never a numerics switch:
/// a request's rows are computed by kernels whose bits do not depend on the seat count or on which seats share a pass
/// (every backend's batched-step test holds each seat's row to its solo row; NVIDIA's matrix-vector product, chosen by a
/// step's row count, is held to the tiled product's bits at every count from 1 to 32 by `tests/f16_matvec.rs` on sm_86
/// and the GB10), so the transcripts are the same at every count. Why 4: with 8 seats in flight one batched pass finishes all
/// clients together, so the median latency equals the tail and the median at 8 clients is worse than whisper.cpp's
/// (M4, 10 cores: base 533 vs 485 ms, small at 32 clients 6468 vs 5043 ms) although throughput is 1.5-1.6 times
/// ahead; with 4 the first requests finish early, and cap 4 wins aggregate, p50 and p95 against whisper.cpp at 8 and 32
/// clients for base and small, for -5 to -6 % aggregate against 8. Measured on that one device: 2 was the best cap at
/// 8 clients there and 4 at 32; one rule for every client count is kept, 4
/// (`evidence/TF-P02-104/whisper-seat-cap-m4-20261105.md`).
///
/// **What a fifth request meets**: no new refusal and no queue of this cap's own. The intake loop
/// (`speech_model.rs`, `while !exhausted && active < this.seats`) takes a request only while fewer than
/// the cap are in flight. Behind it the acceptor runs ahead on purpose, holding up to `ACCEPT_AHEAD`
/// (64) accepted connections in `keepalive.rs` with nothing read from them, and the kernel's listen
/// queue holds a larger burst, so a request waits there until a seat frees. Whether a waiting client
/// gives up first is its own timeout; this note makes no claim about the server's read deadlines for
/// connections the loop has not yet taken. The M5 sweep at 32 clients on 4 seats completed every
/// request (`evidence/TF-P02-104/whisper-seat-cap-m5-20261105.md`).
fn whisper_seats(backend: &str, card: Option<(u32, u32)>, cross_bytes: u64) -> u32 {
    let addressable = match backend {
        "nvidia" => (1_u64 << 33) - 1,
        // every cache of a seat is a buffer of its own: only the width of one batched pass bounds the count
        "apple-gpu" => u64::MAX,
        _ => (1_u64 << 32) - 1,
    };
    let fits = addressable / cross_bytes.max(1);
    u32::try_from(seats_in_flight(backend, card).min(fits).max(1)).unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::{WhisperFit, fitted_whisper_seats, seats_in_flight, whisper_seats};

    /// **A Whisper server's seats are what the room holds past the weights and the working set, a seat its cross region
    /// and self cache, at most the cap** (the coordinator's item of 2026-11-18): 10 GB of room, 3 GB of weights and 1 GB of
    /// working set leave 6 GB, two seats of 2.5 GB; a cap of one holds one; ample room stops at the cap; a room the weights
    /// and working set fill, or one short of a seat, fits none.
    ///
    /// **Mutation.** Leave the working set or the self cache out, or drop the cap: a row moves.
    #[test]
    fn a_whisper_servers_seats_are_what_the_room_holds() {
        const GB: u64 = 1_000_000_000;
        let fit = WhisperFit {
            room: 10 * GB,
            weights: 3 * GB,
            working_set: GB,
            cross: 2 * GB,
            self_cache: GB / 2,
        };
        assert_eq!(fitted_whisper_seats(fit, 4), Some(2));
        assert_eq!(fitted_whisper_seats(fit, 1), Some(1));
        assert_eq!(
            fitted_whisper_seats(
                WhisperFit {
                    room: 100 * GB,
                    ..fit
                },
                4
            ),
            Some(4)
        );
        assert_eq!(
            fitted_whisper_seats(
                WhisperFit {
                    room: 4 * GB,
                    ..fit
                },
                4
            ),
            None
        );
        assert_eq!(
            fitted_whisper_seats(
                WhisperFit {
                    room: 6 * GB,
                    ..fit
                },
                4
            ),
            None,
            "two gigabytes are short of a seat of two and a half"
        );
    }

    /// **Four requests are in flight where the memory admits them, thirty-two on the GB10 and eight on sm_86**: the cap
    /// is a row a backend, and NVIDIA's is keyed by the card's target (compute capability 12.x is sm_121a, 8.6 is sm_86,
    /// the 3090); a 4090 (8.9), an sm_80 card (8.0) and an NVIDIA backend whose driver names no card keep four. The
    /// addressing still bounds the GB10's row (8 GiB of cross regions of 1 GB are eight seats).
    ///
    /// **Mutation.** Give every NVIDIA card eight: the 4090's row answers 8. Key sm_86's row by the major alone: the
    /// 4090 and the 8.0 card answer 8. Key a row by the capability alone: AMD with a capability of 12 or of 8.6 answers
    /// more than 4. Give sm_86 the GB10's row: it answers 32.
    #[test]
    fn four_requests_are_in_flight_thirty_two_on_the_gb10_and_eight_on_sm_86() {
        assert_eq!(seats_in_flight("amd", None), 4);
        assert_eq!(seats_in_flight("apple-gpu", None), 4);
        assert_eq!(seats_in_flight("nvidia", Some((8, 6))), 8);
        assert_eq!(seats_in_flight("nvidia", Some((8, 9))), 4);
        assert_eq!(seats_in_flight("nvidia", Some((8, 0))), 4);
        assert_eq!(seats_in_flight("amd", Some((8, 6))), 4);
        assert_eq!(seats_in_flight("nvidia", None), 4);
        assert_eq!(seats_in_flight("nvidia", Some((12, 1))), 32);
        assert_eq!(seats_in_flight("amd", Some((12, 1))), 4);
        assert_eq!(whisper_seats("apple-gpu", None, 400_000_000), 4);
        assert_eq!(whisper_seats("amd", None, 100_000_000), 4);
        assert_eq!(whisper_seats("nvidia", Some((8, 6)), 1_000_000_000), 8);
        assert_eq!(whisper_seats("nvidia", Some((8, 9)), 1_000_000_000), 4);
        assert_eq!(whisper_seats("nvidia", Some((12, 1)), 1_000_000_000), 8);
        assert_eq!(whisper_seats("nvidia", Some((12, 1)), 100_000_000), 32);
        assert_eq!(whisper_seats("nvidia", Some((8, 6)), 100_000_000), 8);
    }

    #[test]
    fn fewer_are_in_flight_where_the_addressing_admits_fewer() {
        // AMD: 4 GiB of byte offsets; NVIDIA: 8 GiB
        assert_eq!(whisper_seats("amd", None, 2_000_000_000), 2);
        assert_eq!(whisper_seats("amd", None, 5_000_000_000), 1);
        assert_eq!(whisper_seats("nvidia", Some((8, 6)), 3_000_000_000), 2);
        assert_eq!(whisper_seats("nvidia", Some((12, 1)), 3_000_000_000), 2);
        assert_eq!(whisper_seats("nvidia", Some((12, 1)), 1_500_000_000), 5);
        assert_eq!(whisper_seats("apple-gpu", None, u64::MAX), 1);
    }
}
