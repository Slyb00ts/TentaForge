// =============================================================================
// File: speech_model.rs
// Description: The speech model a loop owns over an executor: audio to 16 kHz, cut into independent pieces, each piece's log-mel and tenta_whisper's loops over the group 32 words on a seat of its own, joined and rendered in the requested format.
// Example: let mut model = ExecutorSpeechModel::new("whisper-base", executor, vocabulary, bins, n_vocab, seats, Windows::Independent)?;
// =============================================================================

//! **`SpeechModel` over any executor that has the group 32 words.** A recording is cut into independent
//! pieces (ADR-0060 amendment of 2026-11-30, `tenta_whisper::pieces`), one for a recording of at most
//! 30 s. A piece takes a seat: its first window is encoded into the seat's cross region, the decoder
//! runs on the same seat through the executor's ordinary prefill and decode, and a next window of the
//! piece drops the region and rewinds the seat. Every decision (the cut, the prompt, the suppression,
//! the timestamps, the fallback, the seek, the join) is `tenta-whisper`'s; this file gives the pieces
//! seats and feeds the loops logits rows.

use tenta_audio::mel::{MelBank, Spectrogram};
use tenta_audio::{Limits, to_16k_mono};
use tenta_executor::slot::RequestSlotId;
use tenta_whisper::TokenLayout;
use tenta_whisper::format::render;
use tenta_whisper::pieces::FRAME_SAMPLES;
pub use tenta_whisper::pieces::Windows;
use tenta_whisper::transcribe::{
    SpeechBackend, TextCodec, TranscribeError, TranscribeOptions, Transcript, transcribe,
};

use crate::error::{ServingRefusal, ServingResult, SpeechCode};
use crate::execute::{BatchedStep, SharedExecutor};
use crate::speech_route::{OwnedSpeechRequest, SpeechAnswer, SpeechModel, SpeechRequest};

/// The seconds of zeros the reference appends to the samples before the log-mel.
const PAD_SAMPLES: usize = 30 * 16_000;
/// Positions the seat is promised: the decoder's whole context.
const SEAT_POSITIONS: usize = tenta_whisper::tokens::DECODER_CONTEXT;

/// The vocabulary's bytes, and the zlib length of a text.
struct Codec<'a> {
    entries: &'a [Vec<u8>],
}

impl TextCodec for Codec<'_> {
    fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::new();
        for token in tokens {
            if let Some(entry) = usize::try_from(*token)
                .ok()
                .and_then(|index| self.entries.get(index))
            {
                bytes.extend_from_slice(entry);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn compressed_len(&self, bytes: &[u8]) -> usize {
        miniz_oxide::deflate::compress_to_vec_zlib(bytes, 6).len()
    }
}

/// The executor as the loop's backend: one seat, the position the decoder stands at.
struct SeatBackend<'a> {
    executor: &'a SharedExecutor,
    slot: RequestSlotId,
    bins: u32,
    position: u64,
    /// Wall time spent encoding windows and feeding the decoder, for the timing line.
    spent: [std::time::Duration; 2],
}

impl SpeechBackend for SeatBackend<'_> {
    type Error = ServingRefusal;

    fn encode(&mut self, mel: &[f32]) -> ServingResult<()> {
        let began = std::time::Instant::now();
        let outcome = self.encode_window(mel);
        self.spent[0] += began.elapsed();
        outcome
    }

    fn reset_decoder(&mut self) -> ServingResult<()> {
        self.executor.borrow_mut().truncate_seat(self.slot, 0)?;
        self.position = 0;
        Ok(())
    }

    fn feed(&mut self, tokens: &[u32], rows: &[usize]) -> ServingResult<Vec<Vec<f32>>> {
        let began = std::time::Instant::now();
        let outcome = self.feed_rows(tokens, rows);
        self.spent[1] += began.elapsed();
        outcome
    }
}

impl SeatBackend<'_> {
    fn encode_window(&mut self, mel: &[f32]) -> ServingResult<()> {
        let mut executor = self.executor.borrow_mut();
        executor.truncate_seat(self.slot, 0)?;
        executor.drop_cross(self.slot)?;
        executor.encode_features(self.slot, self.bins, 3000, mel)?;
        self.position = 0;
        Ok(())
    }

    fn feed_rows(&mut self, tokens: &[u32], rows: &[usize]) -> ServingResult<Vec<Vec<f32>>> {
        feed_rows(self.executor, self.slot, &mut self.position, tokens, rows)
    }
}

/// **What a transcription needs besides an executor**: the front end, the vocabulary and the
/// filters. Shared by every request in flight, whichever thread it runs on.
struct Voice {
    layout: TokenLayout,
    bank: MelBank,
    entries: Vec<Vec<u8>>,
    /// The reference's suppress list (`openai/whisper` `SuppressTokens` with `suppress_tokens="-1"`):
    /// the tasks, starts and no-speech token, and the non-speech symbols of this vocabulary.
    suppress: Vec<u32>,
    /// The `prompt` field's encoder over this vocabulary.
    prompt: tenta_whisper::prompt::WhisperPromptEncoder,
    limits: Limits,
    /// How a recording longer than one window is transcribed (`--speech-windows`).
    windows: Windows,
}

/// What the front end makes of a request: the recording at 16 kHz and what every window is decoded with.
struct Prepared {
    samples: Vec<f32>,
    options: TranscribeOptions,
}

/// **Where the pieces of one request are decoded**: seats taken one at a time and given back, each a backend of its own.
/// A request holds at most [`Seats::width`] of them at once.
trait Seats: Sync {
    /// A seat's backend.
    type Backend: SpeechBackend<Error = ServingRefusal> + Send;
    /// The most seats one request may hold at once.
    fn width(&self) -> usize;
    /// A seat, when one is free.
    fn take(&self) -> ServingResult<Self::Backend>;
    /// The seat back, emptied.
    fn give(&self, backend: Self::Backend) -> ServingResult<()>;
    /// A turn on the fast cores for one step of the front end (the audio's decode, a piece's log-mel), where the request runs on a thread of its
    /// own whose model words go to a loop over channels; `None` where the caller may be the loop or a thread that runs the model.
    fn front_end_turn(&self) -> Option<tenta_cpu_simd::FastCoreTurn> {
        None
    }
}

/// **A backend whose encoder already holds a window**: the first encode asked of it, when it is of that same window
/// (every value's bits), only empties the decoder; the encoder's product is the one it holds, which is what the same
/// window through the same encoder would leave again. Any other encode runs.
struct Encoded<'a, B> {
    inner: &'a mut B,
    window: Option<Vec<f32>>,
}

impl<B: SpeechBackend<Error = ServingRefusal>> SpeechBackend for Encoded<'_, B> {
    type Error = ServingRefusal;

    fn encode(&mut self, mel: &[f32]) -> ServingResult<()> {
        let held = self.window.take().is_some_and(|window| {
            window.len() == mel.len()
                && window
                    .iter()
                    .zip(mel)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        });
        if held {
            self.inner.reset_decoder()
        } else {
            self.inner.encode(mel)
        }
    }

    fn reset_decoder(&mut self) -> ServingResult<()> {
        self.inner.reset_decoder()
    }

    fn feed(&mut self, tokens: &[u32], rows: &[usize]) -> ServingResult<Vec<Vec<f32>>> {
        self.inner.feed(tokens, rows)
    }
}

impl Voice {
    /// The front end of one request: the `prompt` field's tokens, the recording at 16 kHz mono, the options.
    fn prepare(&self, request: &SpeechRequest<'_>) -> ServingResult<Prepared> {
        // `transcribe(initial_prompt=…)`'s `tokenizer.encode(" " + prompt.strip())`, refused by
        // name when the text spells a special token, before any audio is read. A prompt that is
        // empty or only whitespace is no prompt: the reference would send `" "` (`[220]`) after
        // `<|startofprev|>`, which an empty form field is not meant to ask for (a deliberate
        // difference).
        let initial_prompt = match request.prompt.filter(|prompt| {
            !prompt
                .trim_matches(tenta_whisper::prompt::is_python_strip_whitespace)
                .is_empty()
        }) {
            Some(prompt) => {
                self.prompt
                    .initial_prompt(prompt)
                    .map_err(|_| ServingRefusal::Speech {
                        code: SpeechCode::PromptUnencodable,
                    })?
            }
            None => Vec::new(),
        };
        let samples = to_16k_mono(request.audio, &self.limits).map_err(|e| audio_refusal(&e))?;
        if samples.len() / FRAME_SAMPLES == 0 {
            return Err(ServingRefusal::Speech {
                code: SpeechCode::AudioUnreadable,
            });
        }
        let space = self
            .entries
            .iter()
            .position(|entry| entry.as_slice() == b" ")
            .and_then(|index| u32::try_from(index).ok());
        let mut blank: Vec<u32> = space.into_iter().collect();
        blank.push(self.layout.eot);
        let mut options = TranscribeOptions::defaults(&self.layout, blank);
        options.suppress.clone_from(&self.suppress);
        options.initial_prompt = initial_prompt;
        options.language = request.language.map(str::to_owned);
        options.task = request.task;
        if let Some(temperature) = request.temperature {
            options.temperatures = vec![temperature as f32];
        }
        Ok(Prepared { samples, options })
    }

    /// The log-mel of `samples` as a file's: the samples with 30 s of zeros appended.
    fn spectrogram(&self, samples: &[f32]) -> Spectrogram {
        let mut padded = Vec::with_capacity(samples.len() + PAD_SAMPLES);
        padded.extend_from_slice(samples);
        padded.resize(samples.len() + PAD_SAMPLES, 0.0);
        Spectrogram::compute(&self.bank, &padded)
    }

    /// **`samples` transcribed as a file of its own** over `backend`: the window loop of `tenta-whisper`, with the
    /// draws of a request from their start. `frames` is the samples' whole frames; none decodes no window and answers
    /// no segment.
    fn transcript<B: SpeechBackend<Error = ServingRefusal>>(
        &self,
        spectrogram: &Spectrogram,
        frames: usize,
        options: &TranscribeOptions,
        backend: &mut B,
    ) -> ServingResult<Transcript> {
        let codec = Codec {
            entries: &self.entries,
        };
        let mut draw = tenta_whisper::transcribe::request_draw();
        transcribe(
            backend,
            &codec,
            &self.layout,
            spectrogram,
            frames,
            options,
            &mut draw,
        )
        .map_err(speech_refusal)
    }

    /// The pieces of a recording under the model's definition: [`tenta_whisper::pieces::cut`], or the whole of it on
    /// the sequential road.
    fn pieces(&self, samples: &[f32]) -> Vec<core::ops::Range<usize>> {
        match self.windows {
            Windows::Independent => tenta_whisper::pieces::cut(samples),
            Windows::Sequential => std::iter::once(0..samples.len()).collect(),
        }
    }

    /// Whether the pieces of a request need a language detected before they start: several pieces, none named.
    fn detects(&self, prepared: &Prepared, pieces: usize) -> bool {
        pieces > 1 && prepared.options.language.is_none() && self.layout.is_multilingual()
    }

    /// The language of a recording that names none, from its first piece's first window `mel`
    /// (`tenta_whisper::pieces::language_of`); the backend's encoder is left holding that window.
    fn language<B: SpeechBackend<Error = ServingRefusal>>(
        &self,
        mel: &[f32],
        backend: &mut B,
    ) -> ServingResult<Option<String>> {
        tenta_whisper::pieces::language_of(backend, &self.layout, mel).map_err(speech_refusal)
    }

    fn rendered(
        request: &SpeechRequest<'_>,
        prepared: &Prepared,
        transcript: &Transcript,
    ) -> SpeechAnswer {
        SpeechAnswer {
            content_type: request.format.content_type(),
            body: render(transcript, request.format, prepared.options.task),
        }
    }

    /// **One request on one seat, its pieces in turn**; the seconds the front end took beside the answer. The text is
    /// [`Self::transcribe_on`]'s: a piece is decoded alone either way.
    fn transcribe<B: SpeechBackend<Error = ServingRefusal>>(
        &self,
        request: &SpeechRequest<'_>,
        backend: &mut B,
    ) -> (ServingResult<SpeechAnswer>, std::time::Duration) {
        let began = std::time::Instant::now();
        let mut prepared = match self.prepare(request) {
            Ok(prepared) => prepared,
            Err(refusal) => return (Err(refusal), began.elapsed()),
        };
        let front_end = began.elapsed();
        let pieces = self.pieces(&prepared.samples);
        let answer = (|| {
            // the first piece's log-mel and first window, where the language is detected on it: its decode then starts on
            // the encoder's product the detection left
            let mut first: Option<(Spectrogram, Vec<f32>)> = None;
            if self.detects(&prepared, pieces.len()) {
                let piece = pieces.first().cloned().unwrap_or_default();
                let spectrogram = self.spectrogram(prepared.samples.get(piece).unwrap_or_default());
                let mel = spectrogram.window(0);
                prepared.options.language = self.language(&mel, backend)?;
                first = Some((spectrogram, mel));
            }
            let mut transcripts = Vec::with_capacity(pieces.len());
            for piece in &pieces {
                let samples = prepared.samples.get(piece.clone()).unwrap_or_default();
                let frames = samples.len() / FRAME_SAMPLES;
                let transcript = match first.take() {
                    Some((spectrogram, mel)) => self.transcript(
                        &spectrogram,
                        frames,
                        &prepared.options,
                        &mut Encoded {
                            inner: &mut *backend,
                            window: Some(mel),
                        },
                    )?,
                    None => self.transcript(
                        &self.spectrogram(samples),
                        frames,
                        &prepared.options,
                        backend,
                    )?,
                };
                transcripts.push((piece.start, transcript));
            }
            Ok(Self::rendered(
                request,
                &prepared,
                &tenta_whisper::pieces::join(transcripts, prepared.samples.len()),
            ))
        })();
        (answer, front_end)
    }

    /// **One request over `seats`, its pieces at once**: up to [`Seats::width`] threads, each taking the next piece,
    /// computing its log-mel, then holding a seat for its decode. The pieces are joined in their order whichever
    /// finished first, and a refusal is the earliest piece's, so the answer does not depend on the seats or the order.
    fn transcribe_on<S: Seats>(
        &self,
        request: &SpeechRequest<'_>,
        seats: &S,
    ) -> ServingResult<SpeechAnswer> {
        let mut prepared = {
            let _turn = seats.front_end_turn();
            self.prepare(request)?
        };
        let pieces = self.pieces(&prepared.samples);
        // the seat the language was detected on, with the first piece's log-mel and first window: the first piece is
        // decoded on it, from the encoder's product the detection left
        let mut detected: Option<(S::Backend, Spectrogram, Vec<f32>)> = None;
        if self.detects(&prepared, pieces.len()) {
            let piece = pieces.first().cloned().unwrap_or_default();
            let spectrogram = {
                let _turn = seats.front_end_turn();
                self.spectrogram(prepared.samples.get(piece).unwrap_or_default())
            };
            let mel = spectrogram.window(0);
            let mut backend = seats.take()?;
            match self.language(&mel, &mut backend) {
                Ok(language) => {
                    prepared.options.language = language;
                    detected = Some((backend, spectrogram, mel));
                }
                Err(refusal) => {
                    seats.give(backend)?;
                    return Err(refusal);
                }
            }
        }
        let detected = std::sync::Mutex::new(detected);
        let prepared = &prepared;
        let next = std::sync::atomic::AtomicUsize::new(0);
        // the earliest piece that failed: the pieces after it are not started, every piece before it is decoded, so the
        // request's refusal is that piece's whichever failed first in time
        let failed = std::sync::atomic::AtomicUsize::new(usize::MAX);
        let done: std::sync::Mutex<Vec<(usize, ServingResult<Transcript>)>> =
            std::sync::Mutex::new(Vec::with_capacity(pieces.len()));
        let work = || {
            loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(piece) = pieces.get(index) else {
                    return;
                };
                if index > failed.load(std::sync::atomic::Ordering::SeqCst) {
                    continue;
                }
                let samples = prepared.samples.get(piece.clone()).unwrap_or_default();
                let frames = samples.len() / FRAME_SAMPLES;
                let held = if index == 0 {
                    detected
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take()
                } else {
                    None
                };
                let outcome = match held {
                    Some((mut backend, spectrogram, mel)) => {
                        let transcript = self.transcript(
                            &spectrogram,
                            frames,
                            &prepared.options,
                            &mut Encoded {
                                inner: &mut backend,
                                window: Some(mel),
                            },
                        );
                        seats.give(backend).and(transcript)
                    }
                    None => {
                        let spectrogram = {
                            let _turn = seats.front_end_turn();
                            self.spectrogram(samples)
                        };
                        seats.take().and_then(|mut backend| {
                            let transcript = self.transcript(
                                &spectrogram,
                                frames,
                                &prepared.options,
                                &mut backend,
                            );
                            seats.give(backend).and(transcript)
                        })
                    }
                };
                if outcome.is_err() {
                    failed.fetch_min(index, std::sync::atomic::Ordering::SeqCst);
                }
                done.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push((index, outcome));
            }
        };
        let workers = seats.width().clamp(1, pieces.len().max(1));
        if workers == 1 {
            work();
        } else {
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(work);
                }
            });
        }
        let mut done = done
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        done.sort_by_key(|(index, _)| *index);
        let mut transcripts = Vec::with_capacity(pieces.len());
        for (index, outcome) in done {
            let start = pieces.get(index).map_or(0, |piece| piece.start);
            transcripts.push((start, outcome?));
        }
        Ok(Self::rendered(
            request,
            prepared,
            &tenta_whisper::pieces::join(transcripts, prepared.samples.len()),
        ))
    }
}

fn speech_refusal(error: TranscribeError<ServingRefusal>) -> ServingRefusal {
    match error {
        TranscribeError::Backend(refusal) => refusal,
        TranscribeError::Layout(_) => ServingRefusal::Speech {
            code: SpeechCode::LanguageUnknown,
        },
        TranscribeError::BadRow | TranscribeError::NoToken => ServingRefusal::ExecutorRefused {
            subject: "speech decoding",
            reason: format!("{error:?}"),
        },
    }
}

/// **A loaded speech model on one executor**: a seat a request in flight.
pub struct ExecutorSpeechModel {
    name: String,
    executor: SharedExecutor,
    seats: usize,
    bins: u32,
    voice: Voice,
}

impl ExecutorSpeechModel {
    /// A model named `name` over `executor`'s first `seats` seats, with the byte vocabulary of its
    /// file and the log-mel bin count and vocabulary width its metadata declares; `windows` is how a
    /// recording longer than one window is transcribed.
    ///
    /// # Errors
    ///
    /// A refusal when the widths name no Whisper layout or no bank, or a seat cannot be promised.
    pub fn new(
        name: &str,
        executor: SharedExecutor,
        entries: Vec<Vec<u8>>,
        bins: u32,
        vocabulary: usize,
        seats: usize,
        windows: Windows,
    ) -> ServingResult<Self> {
        let layout = TokenLayout::from_vocab_size(vocabulary).map_err(|error| {
            ServingRefusal::ExecutorRefused {
                subject: "the speech vocabulary",
                reason: format!("{error:?}"),
            }
        })?;
        let bank = MelBank::new(bins as usize).ok_or(ServingRefusal::ExecutorRefused {
            subject: "the speech mel bank",
            reason: format!("{bins} bins"),
        })?;
        let seats = seats.max(1);
        for seat in 0..seats {
            executor
                .borrow_mut()
                .reserve_seat(RequestSlotId::new(seat as u32), SEAT_POSITIONS)?;
        }
        let mut suppress = tenta_whisper::filters::always_suppressed(&layout);
        suppress.extend(tenta_whisper::filters::non_speech_tokens(&entries));
        let prompt = tenta_whisper::prompt::WhisperPromptEncoder::new(&entries, &layout);
        Ok(Self {
            name: name.to_owned(),
            executor,
            seats,
            bins,
            voice: Voice {
                layout,
                bank,
                entries,
                suppress,
                prompt,
                limits: Limits::default(),
                windows,
            },
        })
    }
}

fn audio_refusal(error: &tenta_audio::AudioError) -> ServingRefusal {
    ServingRefusal::Speech {
        code: match error {
            tenta_audio::AudioError::TooLarge => SpeechCode::AudioTooLarge,
            tenta_audio::AudioError::TooLong => SpeechCode::AudioTooLong,
            _ => SpeechCode::AudioUnreadable,
        },
    }
}

/// What a piece on a seat asks of the executor, sent by its thread to the loop that owns it.
enum Ask {
    Encode(Vec<f32>),
    Reset,
    Feed(Vec<u32>, Vec<usize>),
}

/// The answers of a seat's words.
type Replies = std::sync::mpsc::Receiver<ServingResult<Vec<Vec<f32>>>>;

/// What the threads of the requests in flight send the loop.
enum Message {
    /// A word of the piece on `seat`.
    Word { seat: usize, ask: Ask },
    /// A piece of request `flight` waits for a seat: the seat and its replies go to `grant`.
    Want {
        flight: usize,
        grant: std::sync::mpsc::Sender<(usize, Replies)>,
    },
    /// The piece on `seat` is done; whether the seat emptied goes to `done`.
    Release {
        seat: usize,
        done: std::sync::mpsc::Sender<ServingResult<()>>,
    },
    /// Request `flight` has its answer.
    Finished {
        flight: usize,
        answer: ServingResult<SpeechAnswer>,
    },
}

fn loop_gone() -> ServingRefusal {
    ServingRefusal::ExecutorRefused {
        subject: "a speech request",
        reason: "the loop that owns the executor went away".to_owned(),
    }
}

/// **The backend of a piece running on its own thread**: every word is a message to the loop
/// that owns the executor, which answers it once it has run the word beside the other pieces'.
struct ChannelBackend {
    seat: usize,
    asks: std::sync::mpsc::Sender<Message>,
    replies: Replies,
}

impl ChannelBackend {
    fn ask(&mut self, ask: Ask) -> ServingResult<Vec<Vec<f32>>> {
        self.asks
            .send(Message::Word {
                seat: self.seat,
                ask,
            })
            .map_err(|_| loop_gone())?;
        self.replies.recv().map_err(|_| loop_gone())?
    }
}

impl SpeechBackend for ChannelBackend {
    type Error = ServingRefusal;

    fn encode(&mut self, mel: &[f32]) -> ServingResult<()> {
        self.ask(Ask::Encode(mel.to_vec())).map(|_| ())
    }

    fn reset_decoder(&mut self) -> ServingResult<()> {
        self.ask(Ask::Reset).map(|_| ())
    }

    fn feed(&mut self, tokens: &[u32], rows: &[usize]) -> ServingResult<Vec<Vec<f32>>> {
        self.ask(Ask::Feed(tokens.to_vec(), rows.to_vec()))
    }
}

/// **The loop's seats as one request sees them**: a piece asks for a seat and waits until the loop grants one.
struct ChannelSeats {
    flight: usize,
    width: usize,
    asks: std::sync::mpsc::Sender<Message>,
}

impl Seats for ChannelSeats {
    type Backend = ChannelBackend;

    fn width(&self) -> usize {
        self.width
    }

    fn take(&self) -> ServingResult<ChannelBackend> {
        let (grant, granted) = std::sync::mpsc::channel();
        self.asks
            .send(Message::Want {
                flight: self.flight,
                grant,
            })
            .map_err(|_| loop_gone())?;
        let (seat, replies) = granted.recv().map_err(|_| loop_gone())?;
        Ok(ChannelBackend {
            seat,
            asks: self.asks.clone(),
            replies,
        })
    }

    fn front_end_turn(&self) -> Option<tenta_cpu_simd::FastCoreTurn> {
        Some(tenta_cpu_simd::FastCoreTurn::take())
    }

    fn give(&self, backend: ChannelBackend) -> ServingResult<()> {
        let (done, emptied) = std::sync::mpsc::channel();
        self.asks
            .send(Message::Release {
                seat: backend.seat,
                done,
            })
            .map_err(|_| loop_gone())?;
        emptied.recv().map_err(|_| loop_gone())?
    }
}

/// How long the loop waits for the other pieces' words after the first of a round: the front
/// end of a request that has just been taken in takes longer, and a round does not wait for it.
const ROUND_LINGER: std::time::Duration = std::time::Duration::from_micros(1_500);

/// A seat held by a piece of a request in flight.
struct Flight {
    replies: std::sync::mpsc::Sender<ServingResult<Vec<Vec<f32>>>>,
    position: u64,
}

/// A request in flight and its caller's tag.
struct Boarded {
    flight: usize,
    tag: usize,
}

/// **Who holds which seat and who waits for one.** A piece of request `flight` asks with a ticket (the loop's way to
/// answer it); it is seated at once while a seat is free and waits otherwise. A seat that comes free goes to a piece
/// of the request that holds the fewest seats, the earliest asker among those, so every request in flight keeps a
/// seat while another request's pieces wait for their second.
struct Desk<T> {
    holders: Vec<Option<usize>>,
    waiting: Vec<(usize, T)>,
}

impl<T> Desk<T> {
    fn new(seats: usize) -> Self {
        Self {
            holders: vec![None; seats],
            waiting: Vec::new(),
        }
    }

    /// The seats held.
    fn seated(&self) -> usize {
        self.holders.iter().flatten().count()
    }

    /// The seats request `flight` holds.
    fn held(&self, flight: usize) -> usize {
        self.holders
            .iter()
            .filter(|holder| **holder == Some(flight))
            .count()
    }

    /// A piece of `flight` asks for a seat: the seat and its ticket when one is free, else it waits.
    fn want(&mut self, flight: usize, ticket: T) -> Option<(usize, T)> {
        match self.holders.iter().position(Option::is_none) {
            Some(seat) => {
                if let Some(holder) = self.holders.get_mut(seat) {
                    *holder = Some(flight);
                }
                Some((seat, ticket))
            }
            None => {
                self.waiting.push((flight, ticket));
                None
            }
        }
    }

    /// `seat` comes free: the request and ticket of the piece that takes it, if one waits.
    fn release(&mut self, seat: usize) -> Option<(usize, T)> {
        if let Some(holder) = self.holders.get_mut(seat) {
            *holder = None;
        }
        let mut next: Option<(usize, usize)> = None;
        for (at, (flight, _)) in self.waiting.iter().enumerate() {
            let seats = self.held(*flight);
            if next.is_none_or(|(_, least)| seats < least) {
                next = Some((at, seats));
            }
        }
        let (flight, ticket) = self.waiting.remove(next?.0);
        if let Some(holder) = self.holders.get_mut(seat) {
            *holder = Some(flight);
        }
        Some((flight, ticket))
    }
}

impl ExecutorSpeechModel {
    /// The seat a piece on `slot` was at, emptied, its cross region dropped.
    fn clear(&self, slot: RequestSlotId) -> ServingResult<()> {
        let mut executor = self.executor.borrow_mut();
        executor
            .truncate_seat(slot, 0)
            .and_then(|()| executor.drop_cross(slot))
    }

    /// **The requests of `intake` transcribed up to `seats` at a time**, each on a thread of its
    /// own (front end, the cut into pieces, the join, the text) and each piece on a thread and a seat of its own
    /// against a channel backend; this thread owns the executor and runs what they ask. Encodes and multi-token chunks
    /// run one by one in the order they arrive; every piece's next one-token decode of a round is one
    /// `decode_batched`, so the weights are read once for all of them, whichever requests the pieces belong to.
    #[allow(clippy::too_many_lines)]
    fn stream(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedSpeechRequest, usize)>,
        finish: &mut dyn FnMut(usize, ServingResult<SpeechAnswer>),
    ) -> ServingResult<()> {
        let this = &*self;
        let voice = &this.voice;
        std::thread::scope(|scope| {
            let (asks, inbox) = std::sync::mpsc::channel::<Message>();
            let mut flights: Vec<Option<Flight>> = (0..this.seats).map(|_| None).collect();
            let mut boarded: Vec<Boarded> = Vec::new();
            let mut desk: Desk<std::sync::mpsc::Sender<(usize, Replies)>> = Desk::new(this.seats);
            let mut next_flight = 0_usize;
            let mut exhausted = false;
            // timing of the loop's own work, printed under `--diagnostics whisper-timing` ([`whisper_timing`])
            let mut spent = [std::time::Duration::ZERO; 3];
            let (mut rounds, mut decoded) = (0_u64, 0_u64);
            let mut waited = std::time::Duration::ZERO;
            // seat `seat` goes to a piece: its words are answered on a channel of its own
            let seat_to =
                |flights: &mut Vec<Option<Flight>>,
                 seat: usize,
                 grant: &std::sync::mpsc::Sender<(usize, Replies)>| {
                    let (reply_to, replies) = std::sync::mpsc::channel();
                    if let Some(place) = flights.get_mut(seat) {
                        *place = Some(Flight {
                            replies: reply_to,
                            position: 0,
                        });
                    }
                    // a piece that went away does not release its seat: its request's thread is gone with it, and the
                    // loop ends when that request's answer does not arrive
                    drop(grant.send((seat, replies)));
                };
            loop {
                while !exhausted && boarded.len() < this.seats {
                    let Some((request, tag)) = intake(boarded.is_empty()) else {
                        exhausted = boarded.is_empty();
                        break;
                    };
                    let flight = next_flight;
                    next_flight += 1;
                    let seats = ChannelSeats {
                        flight,
                        width: this.seats,
                        asks: asks.clone(),
                    };
                    scope.spawn(move || {
                        let answer = voice.transcribe_on(&request.borrowed(), &seats);
                        // the loop may be gone if it failed; the answer then has nobody to go to
                        drop(seats.asks.send(Message::Finished { flight, answer }));
                    });
                    boarded.push(Boarded { flight, tag });
                }
                if boarded.is_empty() {
                    if whisper_timing_on() && rounds > 0 {
                        eprintln!(
                            "tenta whisper stream rounds={rounds} decoded={decoded} \
                             encode_ms={:.1} chunks_ms={:.1} batched_decode_ms={:.1} idle_ms={:.1}",
                            spent[0].as_secs_f64() * 1e3,
                            spent[1].as_secs_f64() * 1e3,
                            spent[2].as_secs_f64() * 1e3,
                            waited.as_secs_f64() * 1e3,
                        );
                    }
                    return Ok(());
                }
                // one round: the first message, then the words of the other seated pieces that arrive within the linger
                let waiting_since = std::time::Instant::now();
                let Ok(first) = inbox.recv() else {
                    return Ok(());
                };
                let seated = desk.seated();
                let mut words = usize::from(matches!(first, Message::Word { .. }));
                let mut round = vec![first];
                while words < seated {
                    match inbox.recv_timeout(ROUND_LINGER) {
                        Ok(message) => {
                            words += usize::from(matches!(message, Message::Word { .. }));
                            round.push(message);
                        }
                        Err(_) => break,
                    }
                }
                waited += waiting_since.elapsed();
                rounds += 1;
                let mut decodes: Vec<(usize, u32)> = Vec::new();
                for message in round {
                    match message {
                        Message::Finished { flight, answer } => {
                            if let Some(at) = boarded.iter().position(|r| r.flight == flight) {
                                finish(boarded.remove(at).tag, answer);
                            }
                        }
                        Message::Want { flight, grant } => {
                            if let Some((seat, grant)) = desk.want(flight, grant) {
                                seat_to(&mut flights, seat, &grant);
                            }
                        }
                        Message::Release { seat, done } => {
                            let emptied = this.clear(RequestSlotId::new(seat as u32));
                            if let Some(place) = flights.get_mut(seat) {
                                *place = None;
                            }
                            drop(done.send(emptied));
                            if let Some((_, grant)) = desk.release(seat) {
                                seat_to(&mut flights, seat, &grant);
                            }
                        }
                        Message::Word { seat, ask } => {
                            let slot = RequestSlotId::new(seat as u32);
                            let Some(flight) = flights.get_mut(seat).and_then(Option::as_mut)
                            else {
                                continue;
                            };
                            match ask {
                                Ask::Encode(mel) => {
                                    let began = std::time::Instant::now();
                                    let outcome = this.encode_on(slot, &mel);
                                    spent[0] += began.elapsed();
                                    flight.position = 0;
                                    drop(flight.replies.send(outcome.map(|()| Vec::new())));
                                }
                                Ask::Reset => {
                                    let outcome = this.executor.borrow_mut().truncate_seat(slot, 0);
                                    flight.position = 0;
                                    drop(flight.replies.send(outcome.map(|()| Vec::new())));
                                }
                                Ask::Feed(tokens, rows) => {
                                    if let ([token], [0]) = (tokens.as_slice(), rows.as_slice()) {
                                        decodes.push((seat, *token));
                                    } else {
                                        let began = std::time::Instant::now();
                                        let outcome = feed_rows(
                                            &this.executor,
                                            slot,
                                            &mut flight.position,
                                            &tokens,
                                            &rows,
                                        );
                                        spent[1] += began.elapsed();
                                        drop(flight.replies.send(outcome));
                                    }
                                }
                            }
                        }
                    }
                }
                if !decodes.is_empty() {
                    let began = std::time::Instant::now();
                    decoded += decodes.len() as u64;
                    let steps: Vec<BatchedStep> = decodes
                        .iter()
                        .map(|&(seat, token)| BatchedStep {
                            slot: RequestSlotId::new(seat as u32),
                            token,
                            position: flights
                                .get(seat)
                                .and_then(Option::as_ref)
                                .map_or(0, |flight| flight.position),
                        })
                        .collect();
                    // a refusal prepares nothing; each step is then its own ordinary decode
                    if steps.len() > 1 {
                        drop(this.executor.borrow_mut().decode_batched(&steps));
                    }
                    for step in steps {
                        let seat = step.slot.get() as usize;
                        let outcome =
                            this.executor
                                .borrow_mut()
                                .decode(step.slot, step.token, step.position);
                        if let Some(flight) = flights.get_mut(seat).and_then(Option::as_mut) {
                            flight.position += 1;
                            drop(flight.replies.send(outcome.map(|row| vec![row])));
                        }
                    }
                    spent[2] += began.elapsed();
                }
            }
        })
    }

    fn encode_on(&self, slot: RequestSlotId, mel: &[f32]) -> ServingResult<()> {
        let mut executor = self.executor.borrow_mut();
        executor.truncate_seat(slot, 0)?;
        executor.drop_cross(slot)?;
        executor.encode_features(slot, self.bins, 3000, mel)?;
        Ok(())
    }
}

/// The logits rows `rows` of `tokens` fed to `slot` from `position`, which moves past them. The
/// executor answers the row of a chunk's last token, so each wanted row ends a chunk.
fn feed_rows(
    executor: &SharedExecutor,
    slot: RequestSlotId,
    position: &mut u64,
    tokens: &[u32],
    rows: &[usize],
) -> ServingResult<Vec<Vec<f32>>> {
    let mut done = 0_usize;
    let mut executor = executor.borrow_mut();
    let mut wanted: Vec<usize> = rows.to_vec();
    wanted.sort_unstable();
    wanted.dedup();
    let last = tokens.len().saturating_sub(1);
    if !wanted.contains(&last) {
        wanted.push(last);
    }
    let mut by_row: Vec<(usize, Vec<f32>)> = Vec::new();
    for row in wanted {
        let chunk = tokens
            .get(done..=row)
            .ok_or(ServingRefusal::ExecutorRefused {
                subject: "a speech decoder row",
                reason: "a row past the tokens fed".to_owned(),
            })?;
        let logits = executor.prefill(slot, chunk, *position, true)?;
        *position += chunk.len() as u64;
        done = row + 1;
        by_row.push((
            row,
            logits.ok_or(ServingRefusal::ExecutorRefused {
                subject: "a speech decoder row",
                reason: "the executor answered no row".to_owned(),
            })?,
        ));
    }
    answer_rows(rows, by_row)
}

/// The rows `rows` asks for, in that order, out of the rows a feed produced: a row asked for once is moved out, one asked
/// for again is copied until its last use.
fn answer_rows(rows: &[usize], mut by_row: Vec<(usize, Vec<f32>)>) -> ServingResult<Vec<Vec<f32>>> {
    let missing = || ServingRefusal::ExecutorRefused {
        subject: "a speech decoder row",
        reason: "a wanted row was not produced".to_owned(),
    };
    let mut answers = Vec::with_capacity(rows.len());
    for (at, row) in rows.iter().enumerate() {
        let held = by_row
            .iter_mut()
            .find(|(index, _)| index == row)
            .map(|(_, logits)| logits)
            .ok_or_else(missing)?;
        let again = rows.iter().skip(at + 1).any(|later| later == row);
        answers.push(if again {
            held.clone()
        } else {
            std::mem::take(held)
        });
    }
    Ok(answers)
}

impl SpeechModel for ExecutorSpeechModel {
    fn model(&self) -> &str {
        &self.name
    }

    fn concurrency(&self) -> usize {
        self.seats
    }

    fn transcribe(&mut self, request: &SpeechRequest<'_>) -> ServingResult<SpeechAnswer> {
        let slot = RequestSlotId::new(0);
        let mut backend = SeatBackend {
            executor: &self.executor,
            slot,
            bins: self.bins,
            position: 0,
            spent: [std::time::Duration::ZERO; 2],
        };
        let (served, front_end) = self.voice.transcribe(request, &mut backend);
        if whisper_timing_on() {
            eprintln!(
                "tenta whisper timing front_end_ms={:.1} encode_ms={:.1} decode_ms={:.1}",
                front_end.as_secs_f64() * 1e3,
                backend.spent[0].as_secs_f64() * 1e3,
                backend.spent[1].as_secs_f64() * 1e3
            );
        }
        // The seat goes back empty whatever happened, so the next request starts clean.
        let released = self.clear(slot);
        let answer = served?;
        released?;
        Ok(answer)
    }

    fn transcribe_stream(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(OwnedSpeechRequest, usize)>,
        finish: &mut dyn FnMut(usize, ServingResult<SpeechAnswer>),
    ) -> ServingResult<()> {
        self.stream(intake, finish)
    }
}

/// Set by [`whisper_timing`].
static WHISPER_TIMING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Turns the speech timing lines on** (`tenta --diagnostics whisper-timing`), before any request
/// is served: a transcription's front end, encode and decode times, and a stream's rounds, on
/// standard error. Diagnostic: it changes no answer.
pub fn whisper_timing() {
    WHISPER_TIMING.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`whisper_timing`] was asked.
#[must_use]
pub fn whisper_timing_on() -> bool {
    WHISPER_TIMING.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_whisper::decision::{FallbackThresholds, needs_fallback};

    #[test]
    fn rows_come_back_in_the_order_asked_and_a_repeated_row_is_answered_each_time() {
        let produced = vec![(0, vec![1.0, 2.0]), (3, vec![3.0, 4.0])];
        let got = answer_rows(&[3, 0, 3], produced).expect("rows");
        assert_eq!(got, vec![vec![3.0, 4.0], vec![1.0, 2.0], vec![3.0, 4.0]]);
        let missing = answer_rows(&[1], vec![(0, vec![1.0])]);
        assert!(missing.is_err());
    }

    /// A decoder that answers from the window it was given alone: after the start sequence it says `<|0.00|>`, one
    /// word chosen by the window's log-mel, `<|1.00|>` and the end of text; over the start token alone it answers
    /// English. It counts its windows.
    struct Scripted {
        layout: TokenLayout,
        window: u32,
        fed: Vec<u32>,
        encoded: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        /// Whether its encoder refuses.
        broken: bool,
        /// The language detections asked of every seat: a step over the start token alone.
        detections: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Scripted {
        fn row(&self, upto: usize) -> Vec<f32> {
            let fed = self.fed.get(..=upto).unwrap_or_default();
            let mut row = vec![0.0_f32; self.layout.n_vocab];
            let pick = if fed == [self.layout.sot] {
                self.layout.language_token("en").expect("english")
            } else {
                let start = fed
                    .iter()
                    .rposition(|token| *token == self.layout.transcribe)
                    .map_or(0, |at| at + 1);
                match fed.len() - start {
                    0 => self.layout.timestamp_begin,
                    1 => 1_000 + self.window % 5_000,
                    2 => self.layout.timestamp_begin + 50,
                    _ => self.layout.eot,
                }
            };
            row[pick as usize] = 20.0;
            row
        }
    }

    impl SpeechBackend for Scripted {
        type Error = ServingRefusal;

        fn encode(&mut self, mel: &[f32]) -> ServingResult<()> {
            if self.broken {
                return Err(ServingRefusal::ExecutorRefused {
                    subject: "a scripted seat",
                    reason: "refused".to_owned(),
                });
            }
            self.encoded
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.window = mel.iter().step_by(89).fold(0x811C_9DC5_u32, |hash, value| {
                (hash ^ value.to_bits()).wrapping_mul(0x0100_0193)
            });
            self.fed.clear();
            Ok(())
        }

        fn reset_decoder(&mut self) -> ServingResult<()> {
            self.fed.clear();
            Ok(())
        }

        fn feed(&mut self, tokens: &[u32], rows: &[usize]) -> ServingResult<Vec<Vec<f32>>> {
            let before = self.fed.len();
            if before == 0 && tokens == [self.layout.sot] {
                self.detections
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.fed.extend_from_slice(tokens);
            Ok(rows.iter().map(|row| self.row(before + row)).collect())
        }
    }

    /// `width` scripted seats: how many are out at once and the most that ever were.
    struct ScriptedSeats {
        layout: TokenLayout,
        width: usize,
        out: std::sync::atomic::AtomicUsize,
        most: std::sync::atomic::AtomicUsize,
        encoded: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        detections: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        /// The seat (counted as they are taken) whose encoder refuses, if any.
        refuse: Option<usize>,
        taken: std::sync::atomic::AtomicUsize,
        /// Where the first two seats taken wait for each other, so two pieces are surely seated at once.
        meet: Option<std::sync::Barrier>,
    }

    impl ScriptedSeats {
        fn new(width: usize) -> Self {
            Self {
                layout: TokenLayout::from_vocab_size(51_865).expect("a vocabulary"),
                width,
                out: std::sync::atomic::AtomicUsize::new(0),
                most: std::sync::atomic::AtomicUsize::new(0),
                encoded: std::sync::Arc::default(),
                detections: std::sync::Arc::default(),
                refuse: None,
                taken: std::sync::atomic::AtomicUsize::new(0),
                meet: None,
            }
        }

        fn backend(&self) -> Scripted {
            Scripted {
                layout: self.layout,
                window: 0,
                fed: Vec::new(),
                encoded: std::sync::Arc::clone(&self.encoded),
                detections: std::sync::Arc::clone(&self.detections),
                broken: false,
            }
        }
    }

    impl Seats for ScriptedSeats {
        type Backend = Scripted;

        fn width(&self) -> usize {
            self.width
        }

        fn take(&self) -> ServingResult<Scripted> {
            use std::sync::atomic::Ordering::SeqCst;
            let taken = self.taken.fetch_add(1, SeqCst);
            let broken = self.refuse == Some(taken);
            let out = self.out.fetch_add(1, SeqCst) + 1;
            assert!(out <= self.width, "more seats out than there are");
            if let Some(meet) = self.meet.as_ref().filter(|_| taken < 2) {
                meet.wait();
            }
            self.most.fetch_max(self.out.load(SeqCst), SeqCst);
            Ok(Scripted {
                broken,
                ..self.backend()
            })
        }

        fn give(&self, _backend: Scripted) -> ServingResult<()> {
            self.out.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    fn voice(windows: Windows) -> Voice {
        let layout = TokenLayout::from_vocab_size(51_865).expect("a vocabulary");
        let mut entries: Vec<Vec<u8>> = (0..layout.n_vocab)
            .map(|token| format!(" w{token}").into_bytes())
            .collect();
        entries[220] = b" ".to_vec();
        let prompt = tenta_whisper::prompt::WhisperPromptEncoder::new(&entries, &layout);
        Voice {
            suppress: tenta_whisper::filters::always_suppressed(&layout),
            bank: MelBank::new(80).expect("a bank"),
            layout,
            entries,
            prompt,
            limits: Limits::default(),
            windows,
        }
    }

    /// A 16 kHz mono PCM16 WAVE file of `seconds` of a tone whose pitch and loudness change every second, with a
    /// pause of 0.4 s before each second in `pauses`.
    fn recording(seconds: usize, pauses: &[usize]) -> Vec<u8> {
        let mut samples = Vec::with_capacity(seconds * 16_000);
        for second in 0..seconds {
            let step = 0.05 + 0.011 * (second % 17) as f32;
            let level = 6_000.0 + 900.0 * (second % 7) as f32;
            for i in 0..16_000 {
                let quiet = pauses.contains(&(second + 1)) && i >= 9_600;
                let value = if quiet {
                    0.0
                } else {
                    (i as f32 * step).sin() * level
                };
                samples.push(value as i16);
            }
        }
        let mut wav = Vec::with_capacity(44 + samples.len() * 2);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + samples.len() as u32 * 2).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&16_000_u32.to_le_bytes());
        wav.extend_from_slice(&32_000_u32.to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(samples.len() as u32 * 2).to_le_bytes());
        for sample in samples {
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        wav
    }

    fn request<'a>(audio: &'a [u8], language: Option<&'a str>) -> SpeechRequest<'a> {
        SpeechRequest {
            audio,
            language,
            prompt: None,
            temperature: Some(0.0),
            format: tenta_whisper::format::TranscriptionFormat::VerboseJson,
            task: tenta_whisper::Task::Transcribe,
        }
    }

    /// The starts of the segments of a `verbose_json` body, in order.
    fn starts(body: &str) -> Vec<String> {
        body.split("\"start\":")
            .skip(1)
            .map(|rest| rest.split(',').next().unwrap_or_default().to_owned())
            .collect()
    }

    /// **A recording's answer is one text on one seat, on several, and whichever piece finishes first**: 100 s with
    /// pauses that end at 25 s, 50 s and 75 s are four pieces cut at 24.9 s, 49.9 s and 74.9 s, each decoded as a file of its own, joined in their order
    /// with the piece's start added to its segments. The pieces in turn on one backend (`transcribe`), the pieces on
    /// one scripted seat and on four answer the same bytes; four seats hold several pieces at once (the first two
    /// seats taken wait for each other) and one never more than one.
    ///
    /// **Mutation.** Join the transcripts in the order they finished instead of the pieces': the answers on four
    /// seats differ from run to run and from the one seat's. Leave a piece's start out of the join: every segment
    /// starts at 0.
    #[test]
    fn the_pieces_answer_the_same_bytes_in_turn_and_at_once() {
        let voice = voice(Windows::Independent);
        let audio = recording(100, &[25, 50, 75]);
        let asked = request(&audio, Some("en"));
        let one = ScriptedSeats::new(1);
        let in_turn = voice
            .transcribe(&asked, &mut one.backend())
            .0
            .expect("an answer");
        assert_eq!(
            starts(&in_turn.body),
            ["0", "24.9", "49.9", "74.9"],
            "{}",
            in_turn.body
        );
        assert!(
            in_turn.body.contains("\"duration\":100,"),
            "{}",
            in_turn.body
        );
        let alone = voice.transcribe_on(&asked, &one).expect("an answer");
        assert_eq!(alone, in_turn);
        assert_eq!(one.most.load(std::sync::atomic::Ordering::SeqCst), 1);
        for _ in 0..8 {
            let mut four = ScriptedSeats::new(4);
            four.meet = Some(std::sync::Barrier::new(2));
            assert_eq!(
                voice.transcribe_on(&asked, &four).expect("an answer"),
                in_turn
            );
            assert!(four.most.load(std::sync::atomic::Ordering::SeqCst) > 1);
            assert_eq!(four.out.load(std::sync::atomic::Ordering::SeqCst), 0);
        }
    }

    /// **The sequential road is the window loop over the whole recording, and a recording of one window answers the
    /// same bytes on both roads.** Over 100 s the sequential road encodes four windows of 30 s on one seat and its
    /// segments start at the windows' own offsets; the independent road's start at the cuts. Over 20 s both roads
    /// encode one window and answer the same body.
    ///
    /// **Mutation.** Cut on the sequential road too: its starts are the independent road's.
    #[test]
    fn the_sequential_road_is_the_window_loop_and_one_window_is_the_same_on_both() {
        let long = recording(100, &[25, 50, 75]);
        let sequential = voice(Windows::Sequential);
        let seats = ScriptedSeats::new(4);
        let answer = sequential
            .transcribe_on(&request(&long, Some("en")), &seats)
            .expect("an answer");
        assert_eq!(starts(&answer.body), ["0", "30", "60", "90"]);
        assert_eq!(seats.most.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(seats.encoded.load(std::sync::atomic::Ordering::SeqCst), 4);
        let mut short = recording(20, &[]);
        // 77 samples past the last whole frame
        short.extend_from_slice(&[0u8; 154]);
        let grown = (short.len() - 44) as u32;
        short[40..44].copy_from_slice(&grown.to_le_bytes());
        short[4..8].copy_from_slice(&(36 + grown).to_le_bytes());
        let asked = request(&short, Some("en"));
        let independent = voice(Windows::Independent);
        let seats = ScriptedSeats::new(4);
        let one = independent
            .transcribe_on(&asked, &seats)
            .expect("an answer");
        assert_eq!(seats.encoded.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(
            one,
            sequential
                .transcribe_on(&asked, &ScriptedSeats::new(1))
                .expect("an answer")
        );
        assert_eq!(
            one,
            independent
                .transcribe(&asked, &mut seats.backend())
                .0
                .expect("an answer")
        );
    }

    /// **A recording that names no language has it detected once, on its first piece, before any piece is decoded,
    /// and the detection's encode is the first piece's**: four pieces are four encodes and one detection step, the
    /// answer names English and is, byte for byte, the answer with English named (which has four encodes and no
    /// detection). A recording of one piece is detected inside its own window loop: one encode, one detection.
    ///
    /// **Mutation.** Leave the detection to every piece's own loop: four detections. Encode the first piece's window
    /// again for its decode: five encodes.
    #[test]
    fn a_recording_without_a_language_is_detected_once_on_its_first_piece() {
        let voice = voice(Windows::Independent);
        let audio = recording(100, &[25, 50, 75]);
        let counts = |language: Option<&str>, audio: &[u8]| {
            let seats = ScriptedSeats::new(2);
            let answer = voice
                .transcribe_on(&request(audio, language), &seats)
                .expect("an answer");
            assert!(
                answer.body.contains("\"language\":\"english\""),
                "{}",
                answer.body
            );
            assert_eq!(seats.out.load(std::sync::atomic::Ordering::SeqCst), 0);
            let at_once = (
                seats.encoded.swap(0, std::sync::atomic::Ordering::SeqCst),
                seats
                    .detections
                    .swap(0, std::sync::atomic::Ordering::SeqCst),
            );
            let in_turn = voice
                .transcribe(&request(audio, language), &mut seats.backend())
                .0
                .expect("an answer");
            assert_eq!(answer, in_turn);
            let in_turn = (
                seats.encoded.load(std::sync::atomic::Ordering::SeqCst),
                seats.detections.load(std::sync::atomic::Ordering::SeqCst),
            );
            assert_eq!(at_once, in_turn, "the two roads ask the same words");
            (answer, at_once)
        };
        let (detected, words) = counts(None, &audio);
        assert_eq!(words, (4, 1));
        let (named, words) = counts(Some("en"), &audio);
        assert_eq!(words, (4, 0));
        assert_eq!(detected, named);
        assert_eq!(counts(None, &recording(20, &[])).1, (1, 1));
    }

    /// **A backend that holds a window does not encode it again, once**: the first encode of the same window (every
    /// bit) empties the decoder and leaves the encoder's product; an encode of another window runs, and so does a
    /// second encode of the same one.
    ///
    /// **Mutation.** Skip the first encode whatever the window: the other window is not encoded. Keep the window
    /// after its first use: the second encode of it does not run.
    #[test]
    fn a_window_the_encoder_holds_is_not_encoded_again() {
        let seats = ScriptedSeats::new(1);
        let (window, other) = (vec![0.5_f32, -0.0, 2.0], vec![0.5_f32, 0.0, 2.0]);
        let encodes = || seats.encoded.load(std::sync::atomic::Ordering::SeqCst);
        let mut backend = seats.backend();
        backend.encode(&window).expect("encoded");
        backend.feed(&[seats.layout.sot], &[0]).expect("a step");
        let seen = backend.window;
        {
            let mut held = Encoded {
                inner: &mut backend,
                window: Some(window.clone()),
            };
            held.encode(&window).expect("held");
            assert_eq!(encodes(), 1, "the held window is not encoded again");
            assert!(held.inner.fed.is_empty(), "the decoder is emptied");
            held.encode(&window).expect("encoded");
            assert_eq!(encodes(), 2, "only once");
        }
        assert!(backend.fed.is_empty() && backend.window == seen);
        let mut held = Encoded {
            inner: &mut backend,
            window: Some(window),
        };
        // the same values but for the sign of a zero: another window
        held.encode(&other).expect("encoded");
        assert_eq!(encodes(), 3);
    }

    /// **A piece the backend refuses refuses the request, and every seat taken is given back**, the refused piece's
    /// too.
    ///
    /// **Mutation.** Answer with the pieces that did decode: the request succeeds with a piece missing. Give a seat
    /// back only after a piece that decoded: a seat stays out.
    #[test]
    fn a_refused_piece_refuses_the_request() {
        let voice = voice(Windows::Independent);
        let audio = recording(100, &[25, 50, 75]);
        let mut seats = ScriptedSeats::new(2);
        seats.refuse = Some(2);
        let refused = voice.transcribe_on(&request(&audio, Some("en")), &seats);
        assert!(
            matches!(refused, Err(ServingRefusal::ExecutorRefused { subject, .. }) if subject == "a scripted seat"),
            "{refused:?}"
        );
        assert_eq!(seats.out.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    /// **A piece is seated while a seat is free and waits otherwise, and the seat that comes free goes to a piece of
    /// the request that holds the fewest, the earliest asker among those.** Two seats, request 7 with four pieces and
    /// request 9 with two: 7 takes both seats, its third and fourth pieces and 9's two wait; the first seat free goes
    /// to 9 (it holds none) although 7 asked first, the next to 7's third piece (7 holds none then and 9 one), and
    /// every piece is seated once, no seat twice at a time.
    ///
    /// **Mutation.** First come, first served: the first free seat goes to request 7's third piece. Leave the seat
    /// unmarked on a release: the desk counts one seat held where two are.
    #[test]
    fn a_free_seat_goes_to_the_request_that_holds_the_fewest() {
        let mut desk: Desk<&str> = Desk::new(2);
        assert_eq!(desk.want(7, "7a"), Some((0, "7a")));
        assert_eq!(desk.want(7, "7b"), Some((1, "7b")));
        assert_eq!(desk.want(7, "7c"), None);
        assert_eq!(desk.want(7, "7d"), None);
        assert_eq!(desk.want(9, "9a"), None);
        assert_eq!(desk.want(9, "9b"), None);
        assert_eq!((desk.seated(), desk.held(7), desk.held(9)), (2, 2, 0));
        // seat 0 comes free: request 9 holds none
        assert_eq!(desk.release(0), Some((9, "9a")));
        assert_eq!((desk.seated(), desk.held(7), desk.held(9)), (2, 1, 1));
        // seat 1 (7's): 7 holds none now and 9 one
        assert_eq!(desk.release(1), Some((7, "7c")));
        // seat 0 (9's): 9 holds none, 7 one
        assert_eq!(desk.release(0), Some((9, "9b")));
        assert_eq!(desk.release(1), Some((7, "7d")));
        assert_eq!((desk.seated(), desk.held(7), desk.held(9)), (2, 1, 1));
        // nobody waits: the seats come free and stay free until asked for
        assert_eq!(desk.release(0), None);
        assert_eq!(desk.release(1), None);
        assert_eq!(desk.seated(), 0);
        assert_eq!(desk.want(4, "4a"), Some((0, "4a")));
    }

    /// **The fallback rule on the real compressor**, with the ratios and compressed sizes of real text: legitimately repeated
    /// speech (the JFK sentence two to three times in a window) is accepted by a sure decoding that ended on its own, a
    /// loop of a short phrase or of a sentence repeated past the bound is retried, and so is a decoding cut at the limit
    /// or one that is unsure, whatever its text.
    ///
    /// **Mutation.** Drop the `finished_compressed_bytes` condition: the sentence-length loop at ratio 4.6 passes. Raise
    /// the finished ratio to 20: the long loops pass.
    #[test]
    fn the_fallback_rule_catches_loops_and_accepts_repeated_speech() {
        let codec = Codec { entries: &[] };
        let thresholds = FallbackThresholds::default();
        let sentence = "And so, my fellow Americans, ask not what your country can do for you. \
                        Ask what you can do for your country.";
        let repeat = |unit: &str, times: usize| vec![unit; times].join(" ");
        let judge = |text: &str, average: f32, finished: bool| {
            let bytes = codec.compressed_len(text.as_bytes());
            let ratio = text.len() as f32 / bytes as f32;
            (
                ratio,
                bytes,
                needs_fallback(&thresholds, ratio, bytes, average, None, finished),
            )
        };
        // legitimate speech
        let (ratio, bytes, retry) = judge(&repeat(sentence, 2), -0.11, true);
        assert!(
            (2.4..2.6).contains(&ratio) && bytes >= 64 && !retry,
            "{ratio} {bytes}"
        );
        let (ratio, bytes, retry) = judge(&repeat(sentence, 3), -0.11, true);
        assert!(
            (3.5..4.0).contains(&ratio) && bytes >= 64 && !retry,
            "{ratio} {bytes}"
        );
        // loops that ended on the end of text and are sure of themselves
        for (unit, times) in [
            ("Thank you.", 20),
            ("Thank you.", 40),
            ("I'm going to go to the store and buy some milk.", 6),
            (sentence, 10),
        ] {
            let (ratio, bytes, retry) = judge(&repeat(unit, times), -0.1, true);
            assert!(retry, "{unit} x{times}: ratio {ratio}, {bytes} bytes");
        }
        // the same legitimate text, but cut at the limit or unsure: the reference rule
        assert!(judge(&repeat(sentence, 3), -0.11, false).2);
        assert!(judge(&repeat(sentence, 2), -1.5, true).2);
    }
}
