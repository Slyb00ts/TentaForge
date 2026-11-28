// =============================================================================
// File: speech_model.rs
// Description: The speech model a loop owns over an executor: audio to 16 kHz to log-mel, tenta_whisper's loops over the group 32 words and the decoder on one seat, rendered in the requested format.
// Example: let mut model = ExecutorSpeechModel::new("whisper-base", executor, vocabulary, bins, n_vocab)?;
// =============================================================================

//! **`SpeechModel` over any executor that has the group 32 words.** One seat, one window at a time:
//! the window is encoded into the seat's cross region, the decoder runs on the same seat through
//! the executor's ordinary prefill and decode, and the next window drops the region and rewinds the
//! seat. Every decision (the prompt, the suppression, the timestamps, the fallback, the seek) is
//! `tenta-whisper`'s; this file only feeds it logits rows.

use tenta_audio::mel::{MelBank, Spectrogram};
use tenta_audio::{Limits, to_16k_mono};
use tenta_executor::slot::RequestSlotId;
use tenta_whisper::TokenLayout;
use tenta_whisper::format::render;
use tenta_whisper::transcribe::{
    SpeechBackend, TextCodec, TranscribeError, TranscribeOptions, transcribe,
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
}

impl Voice {
    /// One request, end to end, over `backend`; the seconds the front end took beside the answer.
    fn transcribe<B: SpeechBackend<Error = ServingRefusal>>(
        &self,
        request: &SpeechRequest<'_>,
        backend: &mut B,
    ) -> (ServingResult<SpeechAnswer>, std::time::Duration) {
        let began = std::time::Instant::now();
        let outcome = self.run(request, backend, began);
        (outcome.0, outcome.1)
    }

    fn run<B: SpeechBackend<Error = ServingRefusal>>(
        &self,
        request: &SpeechRequest<'_>,
        backend: &mut B,
        began: std::time::Instant,
    ) -> (ServingResult<SpeechAnswer>, std::time::Duration) {
        let mut front_end = std::time::Duration::ZERO;
        let answer = (|| {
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
            let mut samples =
                to_16k_mono(request.audio, &self.limits).map_err(|e| audio_refusal(&e))?;
            let content_frames = samples.len() / 160;
            if content_frames == 0 {
                return Err(ServingRefusal::Speech {
                    code: SpeechCode::AudioUnreadable,
                });
            }
            samples.resize(samples.len() + PAD_SAMPLES, 0.0);
            let spectrogram = Spectrogram::compute(&self.bank, &samples);
            front_end = began.elapsed();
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
            let codec = Codec {
                entries: &self.entries,
            };
            let mut draw = tenta_whisper::transcribe::request_draw();
            let transcript = transcribe(
                backend,
                &codec,
                &self.layout,
                &spectrogram,
                content_frames,
                &options,
                &mut draw,
            )
            .map_err(|error| match error {
                TranscribeError::Backend(refusal) => refusal,
                TranscribeError::Layout(_) => ServingRefusal::Speech {
                    code: SpeechCode::LanguageUnknown,
                },
                TranscribeError::BadRow | TranscribeError::NoToken => {
                    ServingRefusal::ExecutorRefused {
                        subject: "speech decoding",
                        reason: format!("{error:?}"),
                    }
                }
            })?;
            Ok(SpeechAnswer {
                content_type: request.format.content_type(),
                body: render(&transcript, request.format, options.task),
            })
        })();
        (answer, front_end)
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
    /// file and the log-mel bin count and vocabulary width its metadata declares.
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

/// What a request in flight asks of the executor, sent by its thread to the loop that owns it.
enum Ask {
    Encode(Vec<f32>),
    Reset,
    Feed(Vec<u32>, Vec<usize>),
    Done(ServingResult<SpeechAnswer>),
}

/// A request's seat and what it asks.
struct Message {
    seat: usize,
    ask: Ask,
}

/// **The backend of a request running on its own thread**: every word is a message to the loop
/// that owns the executor, which answers it once it has run the word beside the other requests'.
struct ChannelBackend {
    seat: usize,
    asks: std::sync::mpsc::Sender<Message>,
    replies: std::sync::mpsc::Receiver<ServingResult<Vec<Vec<f32>>>>,
}

impl ChannelBackend {
    fn ask(&mut self, ask: Ask) -> ServingResult<Vec<Vec<f32>>> {
        let gone = || ServingRefusal::ExecutorRefused {
            subject: "a speech request",
            reason: "the loop that owns the executor went away".to_owned(),
        };
        self.asks
            .send(Message {
                seat: self.seat,
                ask,
            })
            .map_err(|_| gone())?;
        self.replies.recv().map_err(|_| gone())?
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

/// How long the loop waits for the other requests' words after the first of a round: the front
/// end of a request that has just been seated takes longer, and a round does not wait for it.
const ROUND_LINGER: std::time::Duration = std::time::Duration::from_micros(1_500);

/// A seat taken by a request in flight.
struct Flight {
    tag: usize,
    replies: std::sync::mpsc::Sender<ServingResult<Vec<Vec<f32>>>>,
    position: u64,
}

impl ExecutorSpeechModel {
    /// The seat a request on `slot` is at, emptied, its cross region dropped.
    fn clear(&self, slot: RequestSlotId) -> ServingResult<()> {
        let mut executor = self.executor.borrow_mut();
        executor
            .truncate_seat(slot, 0)
            .and_then(|()| executor.drop_cross(slot))
    }

    /// **The requests of `intake` transcribed up to `seats` at a time**, each on a thread of its
    /// own (front end, decision loops, text) against a channel backend; this thread owns the
    /// executor and runs what they ask. Encodes and multi-token chunks run one by one in the order
    /// they arrive; every request's next one-token decode of a round is one `decode_batched`, so
    /// the weights are read once for all of them.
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
            let mut active = 0_usize;
            let mut exhausted = false;
            // timing of the loop's own work, printed under `--diagnostics whisper-timing` ([`whisper_timing`])
            let mut spent = [std::time::Duration::ZERO; 3];
            let (mut rounds, mut decoded) = (0_u64, 0_u64);
            let mut waited = std::time::Duration::ZERO;
            loop {
                while !exhausted && active < this.seats {
                    let Some((request, tag)) = intake(active == 0) else {
                        exhausted = active == 0;
                        break;
                    };
                    let seat = flights.iter().position(Option::is_none).unwrap_or(0);
                    let (reply_to, replies) = std::sync::mpsc::channel();
                    let mut backend = ChannelBackend {
                        seat,
                        asks: asks.clone(),
                        replies,
                    };
                    let done = asks.clone();
                    scope.spawn(move || {
                        let (answer, _front_end) =
                            voice.transcribe(&request.borrowed(), &mut backend);
                        // the loop may be gone if it failed; the answer then has nobody to go to
                        drop(done.send(Message {
                            seat,
                            ask: Ask::Done(answer),
                        }));
                    });
                    if let Some(place) = flights.get_mut(seat) {
                        *place = Some(Flight {
                            tag,
                            replies: reply_to,
                            position: 0,
                        });
                    }
                    active += 1;
                }
                if active == 0 {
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
                // one round: the first word, then whatever else arrives within the linger
                let waiting = std::time::Instant::now();
                let Ok(first) = inbox.recv() else {
                    return Ok(());
                };
                let mut round = vec![first];
                while round.len() < active {
                    match inbox.recv_timeout(ROUND_LINGER) {
                        Ok(message) => round.push(message),
                        Err(_) => break,
                    }
                }
                waited += waiting.elapsed();
                rounds += 1;
                let mut decodes: Vec<(usize, u32)> = Vec::new();
                for Message { seat, ask } in round {
                    let slot = RequestSlotId::new(seat as u32);
                    match ask {
                        Ask::Done(answer) => {
                            let cleared = this.clear(slot);
                            let answer = match (answer, cleared) {
                                (Ok(answer), Ok(())) => Ok(answer),
                                (Err(refusal), _) | (Ok(_), Err(refusal)) => Err(refusal),
                            };
                            if let Some(flight) = flights.get_mut(seat).and_then(Option::take) {
                                finish(flight.tag, answer);
                            }
                            active -= 1;
                        }
                        Ask::Encode(mel) => {
                            let began = std::time::Instant::now();
                            let outcome = this.encode_on(slot, &mel);
                            spent[0] += began.elapsed();
                            if let Some(flight) = flights.get_mut(seat).and_then(Option::as_mut) {
                                flight.position = 0;
                                drop(flight.replies.send(outcome.map(|()| Vec::new())));
                            }
                        }
                        Ask::Reset => {
                            let outcome = this.executor.borrow_mut().truncate_seat(slot, 0);
                            if let Some(flight) = flights.get_mut(seat).and_then(Option::as_mut) {
                                flight.position = 0;
                                drop(flight.replies.send(outcome.map(|()| Vec::new())));
                            }
                        }
                        Ask::Feed(tokens, rows) => {
                            let Some(flight) = flights.get_mut(seat).and_then(Option::as_mut)
                            else {
                                continue;
                            };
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
