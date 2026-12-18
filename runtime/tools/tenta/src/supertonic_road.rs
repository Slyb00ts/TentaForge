// =============================================================================
// File: supertonic_road.rs
// Description: The road a Supertonic-3 voice takes: `tenta serve --model voice=<bundle dir>` answers /v1/audio/speech with a WAVE file or raw PCM, the four graphs resident on a backend that carries the tensor graph group and driven by the host.
// Example: tenta serve --backend nvidia --model jarvis=/models/supertonic-3
// =============================================================================

//! **A Supertonic voice is a bundle of four ONNX graphs and a host pipeline** (TF-P02-082). The bundle is a directory in the public release's layout
//! (`onnx/{duration_predictor,text_encoder,vector_estimator,vocoder}.onnx`, `onnx/unicode_indexer.json`, and the styles in `voice_styles/*.json`);
//! each graph is found by its class (ADR-0070 extended to `onnx-graph`), whatever its file's name.
//! There is **no new ABI group**: the graphs run through `TensorGraph` (group 21), each as a `ServedGraph`
//! specialised at its shape, and every graph call is one request through the one entry (`GraphFront::submit` and `GraphFront::finish`), funded from the
//! graph account, exactly as `/v1/tensors` is; up to two calls are on their way at once where the device keeps calls in flight (ABI 67). The pipeline between them is [`tenta_tts::supertonic`], the same on every backend.
//!
//! Loads (`design note of 2026-11-02`, the buckets of 2026-12-03): every [`CallShape::loads`] of each graph, from the shared table of
//! [`tenta_tts::supertonic::TEXT_BUCKETS`] and [`tenta_tts::supertonic::LATENT_BUCKETS`]: the duration predictor and the text encoder at each text bucket,
//! the estimator at each text bucket and each latent bucket from that text bucket's floor, the vocoder at each latent bucket. The weights of a graph are the
//! same bytes in every shape, so a later shape is loaded **beside** the first (`share_graph_weights`, ABI 39): one span a graph where the backend carries
//! the word, one a shape where it does not.
//!
//! **The voice built into the engine is the default one** (owner, 2026-11-28): [`tenta_tts::supertonic::BUILT_IN_STYLES`] are styles of every
//! bundle, and a request that names no `voice` speaks with `--voice`, by default [`tenta_tts::supertonic::DEFAULT_VOICE`]. The bundle's own
//! styles (`voice_styles/*.json`, the public release's ten and any file the operator adds) are voices by their file names; a file named as a
//! built-in style is the operator's and takes its place. An operator's own style files stay the operator's data: read from the directory
//! named, never copied, logged or committed.
//!
//! **A text is read in a language.** The voice reads 31 languages and a text reaches the graphs inside its language's tag
//! ([`tenta_tts::supertonic::normalise`]). A request names it in its `language` field; one that names none is read in `--voice-language`,
//! by default `na`, the release's tag for no named language.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::time::Instant;

use tenta_serving::graph::ServedGraph;
use tenta_serving::graph_charges::GraphCharges;
use tenta_serving::tts::TtsRefusal;
use tenta_serving::tts::supertonic::{
    CHUNK_SILENCE_SAMPLES, CallShape, DEFAULT_SPEED, DEFAULT_STEPS, DEFAULT_VOICE, Graph,
    GraphRunner, LANGUAGES, Language, MAX_CHUNK_IDS, SAMPLE_RATE, SynthesisOptions, TEXT_BUCKETS,
    Tensor, TensorData, UnicodeIndexer, VoiceStyle, is_chunk_too_long, split_chunks, split_in_half,
    synthesize, tensor_frame,
};
use tenta_serving::{
    GraphModel, ServingOutcome, ServingRefusal, ServingRequest, ServingResult, SpeechCode,
    SpeechModel, VoiceAnswer, VoiceRequest,
};

use crate::{Arguments, Command, DEFAULT_BIND, DeclaredModel, plugin_session, serve};

/// The graphs of a bundle, in the order they are loaded: each by its class (ADR-0070 extended to `onnx-graph`; whatever its
/// file's name) and named in the loads' names as the export names it.
const GRAPHS: [(Graph, &str, &str); 4] = [
    (
        Graph::DurationPredictor,
        "supertonic-duration",
        "duration_predictor",
    ),
    (
        Graph::TextEncoder,
        "supertonic-text-encoder",
        "text_encoder",
    ),
    (
        Graph::VectorEstimator,
        "supertonic-vector-estimator",
        "vector_estimator",
    ),
    (Graph::Vocoder, "supertonic-vocoder", "vocoder"),
];

/// The graph of a bundle a graph of `class` is, if any.
fn graph_of(class: tenta_serving::graph::GraphClass) -> Option<Graph> {
    GRAPHS
        .iter()
        .find(|(_, family, _)| class.revision == 1 && class.family == *family)
        .map(|(graph, _, _)| *graph)
}

/// A bundle's ONNX files (`onnx/*.onnx`), the smallest first, then by name.
fn graph_files(path: &Path) -> Vec<std::path::PathBuf> {
    let Ok(entries) = std::fs::read_dir(path.join("onnx")) else {
        return Vec::new();
    };
    let mut files: Vec<(u64, std::path::PathBuf)> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|file| {
            file.extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("onnx"))
        })
        .filter_map(|file| Some((std::fs::metadata(&file).ok()?.len(), file)))
        .collect();
    files.sort();
    files.into_iter().map(|(_, file)| file).collect()
}

/// The operator's bound on one request's characters, by default (the design note's value, a flag's default).
const DEFAULT_MAX_CHARS: usize = 4_096;
/// The operator's bound on one request's chunks, by default.
const DEFAULT_MAX_CHUNKS: usize = 32;
/// The ceilings those bounds may be raised to.
const CEILING_MAX_CHARS: usize = 65_536;
const CEILING_MAX_CHUNKS: usize = 256;

/// **Whether `path` takes the Supertonic road**: a directory holding the unicode indexer and an ONNX file (`onnx/*.onnx`). No
/// file's name or content is judged here: the road finds the four graphs by their classes (ADR-0070 extended to `onnx-graph`,
/// [`bundle_graphs`]) under the graph account and refuses by name a bundle that lacks one, so a bundle of an unknown revision
/// is refused as a Supertonic bundle, never sent down another road.
pub(crate) fn is_supertonic_bundle(path: &Path) -> bool {
    path.is_dir()
        && path.join("onnx/unicode_indexer.json").is_file()
        && !graph_files(path).is_empty()
}

/// **The file of each of a bundle's four graphs, found by its class** (in [`GRAPHS`]' order): every `onnx/*.onnx` file is read
/// through [`crate::GraphFile::read`] (within the graph account) and placed by its class.
///
/// # Errors
/// A file the read refuses; a bundle with no file of a class, naming the class and the files of no Supertonic class; two files
/// of one class.
fn bundle_graphs(
    declared: &DeclaredModel,
    realization: &str,
    account: &std::sync::Arc<tenta_serving::graph_charges::GraphCharges>,
) -> io::Result<[std::path::PathBuf; 4]> {
    let mut found: [Option<(String, std::path::PathBuf)>; 4] = Default::default();
    let mut others: Vec<String> = Vec::new();
    for file in graph_files(&declared.path) {
        let shown = file
            .file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
        let read = crate::GraphFile::read(
            &DeclaredModel {
                name: format!("{}.{shown}", declared.name),
                path: file.clone(),
                budget: None,
                host_budget: None,
                positions: 0,
                encoder_role: None,
            },
            realization,
            account,
        )?;
        let Some(index) = read
            .class
            .and_then(graph_of)
            .and_then(|graph| GRAPHS.iter().position(|(listed, _, _)| *listed == graph))
        else {
            others.push(shown);
            continue;
        };
        if let (Some(slot), Some((_, family, _))) = (found.get_mut(index), GRAPHS.get(index)) {
            if let Some((first, _)) = slot {
                return Err(refusal(format!(
                    "Supertonic bundle `{}`: `{first}` and `{shown}` are both of class {family}-1",
                    declared.name
                )));
            }
            *slot = Some((shown, file));
        }
    }
    let mut files = Vec::with_capacity(4);
    for ((_, family, _), file) in GRAPHS.iter().zip(found) {
        files.push(file.map(|(_, file)| file).ok_or_else(|| {
            refusal(format!(
                "Supertonic bundle `{}` holds no graph of class {family}-1 (its files of no Supertonic class: {})",
                declared.name,
                if others.is_empty() {
                    "none".to_owned()
                } else {
                    others.join(", ")
                }
            ))
        })?);
    }
    files
        .try_into()
        .map_err(|_| refusal("a bundle's four graphs"))
}

fn refusal(message: impl std::fmt::Display) -> io::Error {
    io::Error::other(message.to_string())
}

fn executor_refused(reason: impl std::fmt::Display) -> ServingRefusal {
    ServingRefusal::ExecutorRefused {
        subject: "a voice request",
        reason: reason.to_string(),
    }
}

/// One loaded graph: which it is, the shape it was specialised at, the rows of requests one call carries (`batch`) and the served graph.
struct Slot<'d, 'l> {
    graph: Graph,
    shape: CallShape,
    batch: usize,
    served: ServedGraph<'d, 'l, ()>,
}

/// The symbols a graph is specialised at for `shape` and `batch` rows: `text_length` where the shape has a text bucket, `latent_length` where it has a
/// latent one.
fn shape_symbols(shape: CallShape, batch: usize) -> Vec<(String, u64)> {
    let mut symbols = vec![("batch_size".to_owned(), batch as u64)];
    if shape.text > 0 {
        symbols.push(("text_length".to_owned(), shape.text as u64));
    }
    if shape.latent > 0 {
        symbols.push(("latent_length".to_owned(), shape.latent as u64));
    }
    symbols
}

/// The suffix of a loaded graph's name for `shape` and `batch` rows: `-<frames>` for a latent bucket, `-t<ids>` before it for a text bucket past the first
/// (the first keeps the names the voice had with one text bucket), `-b<rows>` for more than one row.
fn shape_suffix(shape: CallShape, batch: usize) -> String {
    let mut suffix = String::new();
    if TEXT_BUCKETS
        .first()
        .is_some_and(|(first, _)| shape.text > *first)
    {
        suffix.push_str(&format!("-t{}", shape.text));
    }
    if shape.latent > 0 {
        suffix.push_str(&format!("-{}", shape.latent));
    }
    if batch > 1 {
        suffix.push_str(&format!("-b{batch}"));
    }
    suffix
}

/// The rows the estimator is also loaded at, beside its one row, the most first: a round's calls of one shape are run as the most rows
/// loaded that they fill, the rest the same way. Four rows serve English 1.06 to 1.07 times two pairs at eight and 32 clients on the GB10
/// (`evidence/TF-P02-104/gb10-supertonic-four-rows-20261204.md`); the schedule's work cap (`tenta_schedule::graph::GRAPH_WORK_CAP`)
/// admits them up to 128 frames, and a shape it refuses at some rows is served at fewer.
const BATCH_ROWS: [usize; 2] = [4, 2];
/// The requests a voice speaks at once; each has a thread that runs only the host half of its pipeline.
const MAX_IN_FLIGHT: usize = 32;

/// **The runner of the pipeline**: each call is one request through the one entry, its frame funded from the graph account.
struct ServedRunner<'a, 'd, 'l> {
    slots: &'a mut [Slot<'d, 'l>],
    front: &'a mut serve::GraphFront,
    account: &'a Arc<GraphCharges>,
}

impl ServedRunner<'_, '_, '_> {
    /// Whether `graph` is loaded at `batch` rows for `shape`.
    fn has(&self, graph: Graph, shape: CallShape, batch: usize) -> bool {
        self.slots
            .iter()
            .any(|slot| slot.graph == graph && slot.shape == shape && slot.batch == batch)
    }

    /// One call of `graph` at `shape` carrying `batch` rows, run to its end: the first output, flat, rows one after another.
    fn call(
        &mut self,
        graph: Graph,
        shape: CallShape,
        batch: usize,
        inputs: &[Tensor],
    ) -> Result<Vec<f32>, TtsRefusal> {
        let flying = self.submit(graph, shape, batch, inputs)?;
        self.finish(flying)
            .map_err(|refusal| TtsRefusal(refusal.to_string()))
    }

    /// **One call put on its way** (ABI 67): its request built and submitted through the entry on its shape's graph, which
    /// keeps it in flight where the device does; [`Self::finish`] is owed.
    fn submit(
        &mut self,
        graph: Graph,
        shape: CallShape,
        batch: usize,
        inputs: &[Tensor],
    ) -> Result<Flying, TtsRefusal> {
        let at = self
            .slots
            .iter()
            .position(|slot| slot.graph == graph && slot.shape == shape && slot.batch == batch)
            .ok_or_else(|| {
                TtsRefusal(format!(
                    "the voice has no {graph:?} at {} ids, {} frames and {batch} rows",
                    shape.text, shape.latent
                ))
            })?;
        let slot = &mut self.slots[at];
        let body = tensor_frame(GraphModel::model(&slot.served), inputs);
        let funding = self
            .account
            .reserve_transient(body.capacity() as u64)
            .map_err(|refusal| {
                TtsRefusal(format!("the graph account refused a frame: {refusal:?}"))
            })?;
        let request =
            ServingRequest::received_tensor_graph(self.front.operator().presented(), body, funding)
                .map_err(|refusal| TtsRefusal(refusal.to_string()))?;
        let held = self
            .front
            .submit(&request, &mut slot.served)
            .map_err(|error| TtsRefusal(error.to_string()))?;
        Ok(Flying { at, request, held })
    }

    /// **A call [`Self::submit`] put on its way, collected**: the first output, flat, rows one after another; a refusal is the
    /// entry's own, so the caller can tell a busy seat or run (contention) from a fault.
    fn finish(&mut self, flying: Flying) -> Result<Vec<f32>, ServingRefusal> {
        let Flying { at, request, held } = flying;
        let slot = self
            .slots
            .get_mut(at)
            .ok_or(ServingRefusal::GraphRunFault { subject: "a slot" })?;
        let outcome = self.front.finish(held, &mut slot.served);
        drop(request);
        let outcome = outcome?;
        let ServingOutcome::Graph(answer) = &outcome else {
            return Err(ServingRefusal::GraphRunFault {
                subject: "a graph request answered as text",
            });
        };
        let tensor = answer
            .outputs()
            .first()
            .ok_or(ServingRefusal::GraphRunFault {
                subject: "a graph answered no tensor",
            })?;
        Ok(tensor
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    }
}

/// **A call on its way**: the slot it runs on, its request (kept until the call is collected) and the entry's hold of it.
struct Flying {
    at: usize,
    request: ServingRequest,
    held: tenta_serving::entry::HeldTensor,
}

impl GraphRunner for ServedRunner<'_, '_, '_> {
    fn run(
        &mut self,
        graph: Graph,
        shape: CallShape,
        inputs: &[Tensor],
    ) -> Result<Vec<f32>, TtsRefusal> {
        self.call(graph, shape, 1, inputs)
    }
}

/// **The inputs of several calls of one graph as the inputs of one call of that many rows**: each port's tensors joined along the first axis (a row of the
/// batch is the request it was, so its bits are those of its own call).
fn stack(rows: &[&[Tensor]]) -> Vec<Tensor> {
    let ports = rows.first().map_or(0, |row| row.len());
    (0..ports)
        .filter_map(|port| {
            let first = rows.first()?.get(port)?;
            let mut dims = first.dims.clone();
            *dims.first_mut()? = rows.len() as u64;
            // each row's values copied once into a vector reserved for them all (a joined iterator of cloned rows grew its vector a value at a
            // time: 0.5 ms of the voice loop's thread a two-row estimator call on the GB10)
            let tensors = || rows.iter().filter_map(|row| row.get(port));
            let data = match &first.data {
                TensorData::F32(_) => {
                    let len_of = |tensor: &'_ Tensor| match &tensor.data {
                        TensorData::F32(values) => values.len(),
                        TensorData::I64(_) => 0,
                    };
                    let mut values = Vec::with_capacity(tensors().map(len_of).sum());
                    for tensor in tensors() {
                        if let TensorData::F32(row) = &tensor.data {
                            values.extend_from_slice(row);
                        }
                    }
                    TensorData::F32(values)
                }
                TensorData::I64(_) => {
                    let len_of = |tensor: &'_ Tensor| match &tensor.data {
                        TensorData::I64(values) => values.len(),
                        TensorData::F32(_) => 0,
                    };
                    let mut values = Vec::with_capacity(tensors().map(len_of).sum());
                    for tensor in tensors() {
                        if let TensorData::I64(row) = &tensor.data {
                            values.extend_from_slice(row);
                        }
                    }
                    TensorData::I64(values)
                }
            };
            Some(Tensor { dims, data })
        })
        .collect()
}

/// A call's output of `rows` rows cut into the rows' own outputs, or `None` when it does not divide.
fn unstack(output: &[f32], rows: usize) -> Option<Vec<Vec<f32>>> {
    if rows == 0 || !output.len().is_multiple_of(rows) {
        return None;
    }
    Some(
        output
            .chunks_exact(output.len() / rows)
            .map(<[f32]>::to_vec)
            .collect(),
    )
}

/// What a voice reads of a request before it speaks.
struct VoiceConfig {
    indexer: UnicodeIndexer,
    styles: BTreeMap<String, VoiceStyle>,
    default_style: String,
    default_language: Language,
    max_chars: usize,
    max_chunks: usize,
}

/// A request, checked and cut into chunks: everything the speaking of it needs, owned.
struct Prepared {
    chunks: Vec<String>,
    style: VoiceStyle,
    language: Language,
    steps: usize,
    speed: f32,
    seed: u64,
    raw_pcm: bool,
}

impl VoiceConfig {
    /// Checks a request (its length, its style, its language, its speed, its steps) and cuts its text; `counter` is the seed of a request that names none.
    fn prepare(&self, request: &VoiceRequest<'_>, counter: &mut u64) -> ServingResult<Prepared> {
        let invalid = || ServingRefusal::Speech {
            code: SpeechCode::InputInvalid,
        };
        let input = request.input.ok_or_else(invalid)?;
        if input.chars().count() > self.max_chars {
            return Err(ServingRefusal::Speech {
                code: SpeechCode::InputTooLong,
            });
        }
        let style_name = request.voice.unwrap_or(&self.default_style);
        let style = self
            .styles
            .get(style_name)
            .cloned()
            .ok_or(ServingRefusal::Speech {
                code: SpeechCode::VoiceUnknown,
            })?;
        let language = match request.language {
            None => self.default_language,
            Some(code) => Language::named(code).ok_or(ServingRefusal::Speech {
                code: SpeechCode::LanguageUnknown,
            })?,
        };
        // `speed` 1.0 is the voice's own pace: the model's (tuned at DEFAULT_SPEED), and the style's over it (`VoiceStyle::pace`, which
        // `synthesize` applies: it gives a paced chunk spare time and speaks a loud end again, so the pace is not multiplied in here)
        let speed = match request.speed {
            None => DEFAULT_SPEED,
            Some(s) if s.is_finite() && (0.5..=2.0).contains(&s) => DEFAULT_SPEED * s as f32,
            Some(_) => return Err(invalid()),
        };
        let steps = request
            .steps
            .map_or(DEFAULT_STEPS, |s| s.clamp(1, 16) as usize);
        let seed = request.seed.unwrap_or_else(|| {
            *counter = counter.wrapping_add(1);
            *counter
        });
        let chunks = split_chunks(
            &self.indexer,
            input,
            language,
            MAX_CHUNK_IDS,
            self.max_chunks,
        )
        .map_err(|error| {
            if error.0.contains("chunks") || error.0.contains("longer") {
                ServingRefusal::Speech {
                    code: SpeechCode::InputTooLong,
                }
            } else {
                invalid()
            }
        })?;
        Ok(Prepared {
            chunks,
            style,
            language,
            steps,
            speed,
            seed,
            raw_pcm: request.raw_pcm,
        })
    }
}

/// One chunk, cut in two (recursively, three deep at most) when its duration overflows the largest bucket.
fn speak_chunk<R: GraphRunner>(
    runner: &mut R,
    indexer: &UnicodeIndexer,
    text: &str,
    style: &VoiceStyle,
    options: &SynthesisOptions,
    depth: usize,
) -> ServingResult<Vec<f32>> {
    match synthesize(runner, indexer, style, text, options) {
        Ok(audio) => Ok(audio.samples),
        Err(error) if is_chunk_too_long(&error) && depth < 3 => {
            let Some((head, tail)) = split_in_half(text) else {
                return Err(ServingRefusal::Speech {
                    code: SpeechCode::InputTooLong,
                });
            };
            let mut samples = speak_chunk(runner, indexer, &head, style, options, depth + 1)?;
            samples.extend(std::iter::repeat_n(0.0, CHUNK_SILENCE_SAMPLES));
            let next = SynthesisOptions {
                seed: options.seed.wrapping_add(1),
                ..*options
            };
            samples.extend(speak_chunk(
                runner,
                indexer,
                &tail,
                style,
                &next,
                depth + 1,
            )?);
            Ok(samples)
        }
        Err(error) if is_chunk_too_long(&error) => Err(ServingRefusal::Speech {
            code: SpeechCode::InputTooLong,
        }),
        Err(error) => Err(executor_refused(error)),
    }
}

/// **Speaks a prepared request** on any runner: its chunks one after another with the silence between them, then the WAVE file or the raw PCM.
fn speak_prepared<R: GraphRunner>(
    runner: &mut R,
    indexer: &UnicodeIndexer,
    prepared: &Prepared,
) -> ServingResult<VoiceAnswer> {
    let mut samples: Vec<f32> = Vec::new();
    for (index, chunk) in prepared.chunks.iter().enumerate() {
        if index > 0 {
            samples.extend(std::iter::repeat_n(0.0, CHUNK_SILENCE_SAMPLES));
        }
        let options = SynthesisOptions {
            seed: prepared.seed.wrapping_add(index as u64),
            steps: prepared.steps,
            speed: prepared.speed,
            language: prepared.language,
            min_bucket: 0,
        };
        samples.extend(speak_chunk(
            runner,
            indexer,
            chunk,
            &prepared.style,
            &options,
            0,
        )?);
    }
    let bytes = if prepared.raw_pcm {
        samples
            .iter()
            .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32_767.0).round() as i16).to_le_bytes())
            .collect()
    } else {
        tenta_serving::tts::wav::encode_pcm16(&samples, SAMPLE_RATE)
    };
    Ok(VoiceAnswer {
        content_type: if prepared.raw_pcm {
            "audio/pcm"
        } else {
            "audio/wav"
        },
        body: bytes,
        license: Some("OpenRAIL-M"),
        seed: Some(prepared.seed),
        audio_millis: Some(samples.len() as u64 * 1000 / u64::from(SAMPLE_RATE)),
    })
}

/// A graph call a request's thread asks of the loop, and the way the answer comes back.
struct Call {
    graph: Graph,
    shape: CallShape,
    inputs: Vec<Tensor>,
    reply: mpsc::Sender<Result<Vec<f32>, TtsRefusal>>,
}

/// What a request's thread tells the loop.
enum Event {
    Call(Call),
    Done(usize, ServingResult<VoiceAnswer>),
}

/// **The runner of a request's thread**: a call is posted to the loop (the only thread that touches the plugin) and waited for.
struct ChannelRunner {
    events: mpsc::Sender<Event>,
    reply: mpsc::Sender<Result<Vec<f32>, TtsRefusal>>,
    answers: mpsc::Receiver<Result<Vec<f32>, TtsRefusal>>,
}

impl GraphRunner for ChannelRunner {
    fn run(
        &mut self,
        graph: Graph,
        shape: CallShape,
        inputs: &[Tensor],
    ) -> Result<Vec<f32>, TtsRefusal> {
        let lost = || TtsRefusal("the voice loop went away".to_owned());
        self.events
            .send(Event::Call(Call {
                graph,
                shape,
                inputs: inputs.to_vec(),
                reply: self.reply.clone(),
            }))
            .map_err(|_| lost())?;
        self.answers.recv().map_err(|_| lost())?
    }
}

/// The voice behind the speech route.
struct VoiceModel<'d, 'l> {
    name: String,
    slots: Vec<Slot<'d, 'l>>,
    front: serve::GraphFront,
    account: Arc<GraphCharges>,
    config: VoiceConfig,
    seed: u64,
}

impl SpeechModel for VoiceModel<'_, '_> {
    fn model(&self) -> &str {
        &self.name
    }

    fn reads_text(&self) -> bool {
        true
    }

    fn transcribe(
        &mut self,
        _request: &tenta_serving::SpeechRequest<'_>,
    ) -> ServingResult<tenta_serving::SpeechAnswer> {
        Err(ServingRefusal::Speech {
            code: SpeechCode::ModelNotSpeech,
        })
    }

    fn synthesize(&mut self, request: &VoiceRequest<'_>) -> ServingResult<VoiceAnswer> {
        let prepared = self.config.prepare(request, &mut self.seed)?;
        let mut runner = ServedRunner {
            slots: &mut self.slots,
            front: &mut self.front,
            account: &self.account,
        };
        speak_prepared(&mut runner, &self.config.indexer, &prepared)
    }

    fn voice_concurrency(&self) -> usize {
        MAX_IN_FLIGHT
    }

    /// **Speaks several requests at once, their estimator steps sharing a call.** Each request has a thread that runs the host half of its pipeline
    /// and posts its graph calls here; this thread (the one that touches the plugin) waits until every thread is waiting for it, then runs what they
    /// posted: the estimator's calls at one bucket as one call of the most rows loaded that they fill ([`BATCH_ROWS`]), every other call as it is,
    /// two calls on their way at once ([`IN_FLIGHT`]). A row of a batch is its own request's
    /// call, so its bits do not depend on who it was batched with.
    fn synthesize_stream(
        &mut self,
        intake: &mut dyn FnMut(bool) -> Option<(tenta_serving::OwnedVoiceRequest, usize)>,
        finish: &mut dyn FnMut(usize, ServingResult<VoiceAnswer>),
    ) -> ServingResult<()> {
        let Self {
            slots,
            front,
            account,
            config,
            seed,
            ..
        } = self;
        let mut runner = ServedRunner {
            slots,
            front,
            account,
        };
        let indexer = &config.indexer;
        let (events, inbox) = mpsc::channel::<Event>();
        std::thread::scope(|scope| {
            let mut active = 0_usize;
            let mut pending: Vec<Call> = Vec::new();
            let mut open = true;
            loop {
                while open && active < MAX_IN_FLIGHT {
                    let block = active == 0;
                    let Some((request, tag)) = intake(block) else {
                        if block {
                            open = false;
                        }
                        break;
                    };
                    match config.prepare(&request.borrowed(), seed) {
                        Err(refusal) => finish(tag, Err(refusal)),
                        Ok(prepared) => {
                            active += 1;
                            let events = events.clone();
                            scope.spawn(move || {
                                let (reply, answers) = mpsc::channel();
                                let mut runner = ChannelRunner {
                                    events: events.clone(),
                                    reply,
                                    answers,
                                };
                                let spoken =
                                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        speak_prepared(&mut runner, indexer, &prepared)
                                    }))
                                    .unwrap_or_else(|_| {
                                        Err(executor_refused("a request thread panicked"))
                                    });
                                drop(events.send(Event::Done(tag, spoken)));
                            });
                        }
                    }
                }
                if active == 0 {
                    if open {
                        continue;
                    }
                    return Ok(());
                }
                // wait for a thread to act, then take what the others have already done
                let Ok(first) = inbox.recv() else {
                    return Ok(());
                };
                let mut handle = |event: Event, pending: &mut Vec<Call>| match event {
                    Event::Call(call) => pending.push(call),
                    Event::Done(tag, answer) => {
                        active -= 1;
                        finish(tag, answer);
                    }
                };
                handle(first, &mut pending);
                while let Ok(event) = inbox.try_recv() {
                    handle(event, &mut pending);
                }
                // every thread waiting for this one: run what they posted
                if !pending.is_empty() && pending.len() == active {
                    run_pending(&mut runner, std::mem::take(&mut pending));
                }
            }
        })
    }
}

/// The calls the voice loop keeps on their way at once (ABI 67's two calls in flight a device): a round's next call is submitted
/// while the one before it runs, so the device runs two calls' kernels side by side.
const IN_FLIGHT: usize = 2;

/// **Runs the calls the request threads posted**: estimator calls of one shape as one call of the most rows loaded that they fill
/// ([`BATCH_ROWS`]), every other call alone, submitted in the order they were posted with up to [`IN_FLIGHT`] on their way at once
/// (each call on its own seats, so its bits are those it has alone). A call refused for contention (its graph's seats or the
/// device's calls all held) is run again once every call on its way is collected; a batch that is otherwise refused is run as its
/// calls one by one, which answer the same bits.
fn run_pending(runner: &mut ServedRunner<'_, '_, '_>, calls: Vec<Call>) {
    let mut flying: std::collections::VecDeque<(Vec<Call>, Result<Flying, TtsRefusal>)> =
        std::collections::VecDeque::new();
    let mut again: Vec<Vec<Call>> = Vec::new();
    for group in group_calls(runner, calls) {
        if flying.len() == IN_FLIGHT
            && let Some((landing, call)) = flying.pop_front()
        {
            land(runner, landing, call, &mut again);
        }
        let submitted = submit_group(runner, &group);
        flying.push_back((group, submitted));
    }
    while let Some((landing, call)) = flying.pop_front() {
        land(runner, landing, call, &mut again);
    }
    for group in again {
        let answered = submit_group(runner, &group).and_then(|call| {
            runner
                .finish(call)
                .map_err(|refusal| TtsRefusal(refusal.to_string()))
        });
        answer_group(runner, group, answered);
    }
}

/// **A round's calls as the calls the loop submits**: estimator calls of one shape gathered into the most rows loaded that they
/// fill, the rest the same way, every other call alone, in the order of each group's first call.
fn group_calls(runner: &ServedRunner<'_, '_, '_>, calls: Vec<Call>) -> Vec<Vec<Call>> {
    let mut calls: Vec<Option<Call>> = calls.into_iter().map(Some).collect();
    let mut groups = Vec::new();
    for at in 0..calls.len() {
        let Some(first) = calls.get_mut(at).and_then(Option::take) else {
            continue;
        };
        let mates: Vec<usize> = if first.graph == Graph::VectorEstimator {
            (at + 1..calls.len())
                .filter(|&other| {
                    calls
                        .get(other)
                        .and_then(Option::as_ref)
                        .is_some_and(|call| call.graph == first.graph && call.shape == first.shape)
                })
                .collect()
        } else {
            Vec::new()
        };
        let rows = BATCH_ROWS
            .into_iter()
            .find(|&rows| rows <= mates.len() + 1 && runner.has(first.graph, first.shape, rows))
            .unwrap_or(1);
        let mut group = vec![first];
        group.extend(
            mates
                .into_iter()
                .take(rows - 1)
                .filter_map(|other| calls.get_mut(other).and_then(Option::take)),
        );
        groups.push(group);
    }
    groups
}

/// One group's call put on its way: its calls' inputs stacked into one call of as many rows (one call is its own inputs).
fn submit_group(
    runner: &mut ServedRunner<'_, '_, '_>,
    group: &[Call],
) -> Result<Flying, TtsRefusal> {
    let first = group
        .first()
        .ok_or_else(|| TtsRefusal("an empty group".to_owned()))?;
    if group.len() == 1 {
        return runner.submit(first.graph, first.shape, 1, &first.inputs);
    }
    let inputs: Vec<&[Tensor]> = group.iter().map(|call| call.inputs.as_slice()).collect();
    runner.submit(first.graph, first.shape, group.len(), &stack(&inputs))
}

/// **A group's call collected and answered**: a contention refusal sends the group to be run again once nothing is on its way.
fn land(
    runner: &mut ServedRunner<'_, '_, '_>,
    group: Vec<Call>,
    call: Result<Flying, TtsRefusal>,
    again: &mut Vec<Vec<Call>>,
) {
    let answered = match call {
        Ok(call) => match runner.finish(call) {
            Ok(output) => Ok(output),
            Err(refusal) if is_contention(&refusal) => {
                again.push(group);
                return;
            }
            Err(refusal) => Err(TtsRefusal(refusal.to_string())),
        },
        Err(refusal) => Err(refusal),
    };
    answer_group(runner, group, answered);
}

/// A busy seat, run or account growth: retryable, with no effect.
fn is_contention(refusal: &ServingRefusal) -> bool {
    matches!(
        refusal,
        ServingRefusal::GraphBusy(_)
            | ServingRefusal::GraphMemoryBusy(_)
            | ServingRefusal::GraphSeatsBusy { .. }
    )
}

/// **A group's answer to its calls**: one call takes the output as it is; a batch's output is cut into its rows, each call taking
/// its own, and a batch with no answer is run as its calls one by one.
fn answer_group(
    runner: &mut ServedRunner<'_, '_, '_>,
    group: Vec<Call>,
    answered: Result<Vec<f32>, TtsRefusal>,
) {
    let mut group = group;
    if group.len() == 1
        && let Some(call) = group.pop()
    {
        drop(call.reply.send(answered));
        return;
    }
    let rows = answered
        .ok()
        .and_then(|output| unstack(&output, group.len()))
        .filter(|rows| rows.len() == group.len());
    match rows {
        Some(rows) => {
            for (call, row) in group.into_iter().zip(rows) {
                drop(call.reply.send(Ok(row)));
            }
        }
        None => {
            for call in group {
                let answer = runner.call(call.graph, call.shape, 1, &call.inputs);
                drop(call.reply.send(answer));
            }
        }
    }
}

/// **The styles a bundle speaks with**: the engine's built-in ones, then every `*.json` of the bundle's `voice_styles` directory by file
/// stem (a file named as a built-in style takes its place, at the model's pace: a pace is a built-in style's, never a file's). A bundle with
/// no such directory speaks with the built-in ones alone.
fn read_styles(bundle: &Path) -> io::Result<BTreeMap<String, VoiceStyle>> {
    let directory = bundle.join("voice_styles");
    let mut styles: BTreeMap<String, VoiceStyle> = VoiceStyle::built_in()
        .map_err(refusal)?
        .into_iter()
        .map(|(name, style)| (name.to_owned(), style))
        .collect();
    let entries = match std::fs::read_dir(&directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(styles),
        Err(error) => {
            return Err(refusal(format!(
                "the styles directory {}: {error}",
                directory.display()
            )));
        }
    };
    for entry in entries {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let text = std::fs::read_to_string(&path)?;
        let style = VoiceStyle::parse(&text)
            .map_err(|error| refusal(format!("the style `{stem}`: {error}")))?;
        styles.insert(stem.to_owned(), style);
    }
    Ok(styles)
}

/// **The style a request that names none speaks with**: the operator's `--voice`, else the built-in voice. A name no style carries is
/// refused at the start with the names there are, never at the first request.
fn default_voice(
    written: Option<&str>,
    styles: &BTreeMap<String, VoiceStyle>,
) -> io::Result<String> {
    let name = written.unwrap_or(DEFAULT_VOICE);
    if styles.contains_key(name) {
        return Ok(name.to_owned());
    }
    Err(refusal(format!(
        "--voice {name}: the voice has no style of that name; it has {}",
        styles
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ")
    )))
}

/// **The language a request that names none is read in**: the operator's `--voice-language`, else no named language (`na`). A code the voice has no tag for is
/// refused at the start with the codes there are.
fn default_language(written: Option<&str>) -> io::Result<Language> {
    let Some(code) = written else {
        return Ok(Language::UNNAMED);
    };
    Language::named(code).ok_or_else(|| {
        refusal(format!(
            "--voice-language {code}: the voice reads {}",
            LANGUAGES.join(", ")
        ))
    })
}

fn flag_bound(
    name: &str,
    written: Option<&str>,
    default: usize,
    ceiling: usize,
) -> io::Result<usize> {
    match written {
        None => Ok(default),
        Some(text) => text
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=ceiling).contains(n))
            .ok_or_else(|| refusal(format!("{name} is a number from 1 to {ceiling}"))),
    }
}

/// **`serve` over one Supertonic voice.**
pub(crate) fn execute_supertonic(
    arguments: &Arguments,
    opening: &mut plugin_session::OriginalPluginHostOpening,
) -> io::Result<()> {
    let [declared] = arguments.models.as_slice() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a voice is served alone: one `--model name=<Supertonic bundle directory>`",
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
    if !crate::backend::serves_tensor_graphs(arguments.backend) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "the `{}` backend declares the tensor graph group (ABI group 21) absent, so it serves no Supertonic voice yet",
                arguments.backend.as_str()
            ),
        ));
    }
    let started = Instant::now();
    let bundle = declared.path.as_path();
    let indexer = UnicodeIndexer::parse(&std::fs::read_to_string(
        bundle.join("onnx/unicode_indexer.json"),
    )?)
    .map_err(refusal)?;
    let styles = read_styles(bundle)?;
    let default_style = default_voice(arguments.voice.as_deref(), &styles)?;
    let default_language = default_language(arguments.voice_language.as_deref())?;
    let max_chars = flag_bound(
        "--speech-max-chars",
        arguments.speech_max_chars.as_deref(),
        DEFAULT_MAX_CHARS,
        CEILING_MAX_CHARS,
    )?;
    let max_chunks = flag_bound(
        "--speech-max-chunks",
        arguments.speech_max_chunks.as_deref(),
        DEFAULT_MAX_CHUNKS,
        CEILING_MAX_CHUNKS,
    )?;
    // the graphs' device, account and source row, as `execute_graphs` opens them
    let quota = crate::backend::graph_class_quota(arguments.backend);
    let host = plugin_session::PluginHost::opened_on(opening, arguments.backend)?;
    // the device ceiling `--vram`, as `execute_graphs` holds it (the ADR-0047 amendment of 2026-12-01)
    if let Some(ceiling) = crate::graph_ceiling_of(arguments)? {
        host.hold_under(ceiling);
    }
    let device = host.open_graph_device()?;
    let capabilities = host.graph_report_under_the_ceiling(device.capabilities()?)?;
    let limits = tenta_serving::placement::graph_limit_of_report(
        &capabilities,
        &crate::memory_ceiling::under_the_device_or_ram(crate::backend::system_memory_or_os()),
        quota,
    )?;
    let account = Arc::new(GraphCharges::of_limits(limits));
    let (_pool, pool_charge) =
        tenta_serving::graph::charge_worker_pool(&account).map_err(|refusal| {
            io::Error::other(format!(
                "the CPU worker pool does not fit the graph account: {refusal:?}"
            ))
        })?;
    let loan = device.loan()?;
    let declaration = tenta_serving::graph::GraphDeclaration::declared(
        &tenta_serving::graph::processor_declaration(None),
        &format!(
            "tenta-graph-deployment/1 route=audio.speech seats={} max-requests=1",
            serve::GRAPH_SEATS
        ),
    )
    .map_err(serve::refusal_as_io)?;
    let owner = serve::local_tenant()?;
    // every shape of each graph (`CallShape::loads`), each later shape beside the first of its graph
    let mut slots: Vec<Slot<'_, '_>> = Vec::new();
    let mut loaded: io::Result<()> = Ok(());
    // the four graphs by their classes, then each file read once for all its shapes (`crate::GraphFile`); the estimator's is
    // kept for its batched loads
    let paths = bundle_graphs(declared, arguments.backend.realization_id(), &account);
    let paths = match paths {
        Ok(paths) => paths,
        Err(error) => {
            loaded = Err(error);
            Default::default()
        }
    };
    let mut estimator_file: Option<crate::GraphFile> = None;
    'loads: for ((graph, family, file), path) in GRAPHS.into_iter().zip(&paths) {
        if loaded.is_err() {
            break 'loads;
        }
        let read = crate::GraphFile::read(
            &DeclaredModel {
                name: format!("{}.{file}", declared.name),
                path: path.clone(),
                budget: None,
                host_budget: None,
                positions: 0,
                encoder_role: None,
            },
            arguments.backend.realization_id(),
            &account,
        );
        let read = match read {
            // the file is the class it was found as (it is read again here, and a file may change between the two reads)
            Ok(read) if read.class.and_then(graph_of) == Some(graph) => read,
            Ok(_) => {
                loaded = Err(refusal(format!(
                    "Supertonic bundle `{}`: `{}` is no longer of class {family}-1",
                    declared.name,
                    path.display()
                )));
                break 'loads;
            }
            Err(error) => {
                loaded = Err(error);
                break 'loads;
            }
        };
        let speech = crate::precision::takes_speech_operands(read.class);
        for shape in CallShape::loads(graph) {
            let part = DeclaredModel {
                name: format!("{}.{file}{}", declared.name, shape_suffix(shape, 1)),
                path: path.clone(),
                budget: None,
                host_budget: None,
                positions: 0,
                encoder_role: None,
            };
            let donors: Vec<&tenta_serving::graph::LoadedGraph> = slots
                .iter()
                .filter(|slot| slot.graph == graph)
                .map(|slot| slot.served.graph())
                .collect();
            match crate::load_graph_at(
                &device,
                &loan,
                &account,
                &part,
                &read,
                arguments.backend.realization_id(),
                owner,
                &declaration,
                shape_symbols(shape, 1),
                &donors,
                &arguments.precision,
                None,
                // the speech default's operands go to the classes that take them (`precision::SPEECH_OPERANDS`)
                speech,
            ) {
                Ok(served) => {
                    drop(donors);
                    slots.push(Slot {
                        graph,
                        shape,
                        batch: 1,
                        served,
                    });
                }
                Err(error) => {
                    loaded = Err(error);
                    break 'loads;
                }
            }
        }
        if graph == Graph::VectorEstimator {
            estimator_file = Some(read);
        }
    }
    // **the estimator at each of [`BATCH_ROWS`], the fewest first** (a smaller batch keeps its room under a tight account) for every shape the
    // schedule's work cap lets it (a refusal is a shape that is served at fewer rows, never a failed start), each beside the estimator's weights
    // already loaded
    let mut batch_variants = 0_usize;
    let estimator_path = GRAPHS
        .iter()
        .position(|(graph, _, _)| *graph == Graph::VectorEstimator)
        .and_then(|index| paths.get(index))
        .cloned()
        .unwrap_or_default();
    if let (Ok(()), Some(file)) = (&loaded, &estimator_file) {
        for (rows, shape) in BATCH_ROWS.into_iter().rev().flat_map(|rows| {
            CallShape::loads(Graph::VectorEstimator)
                .into_iter()
                .map(move |shape| (rows, shape))
        }) {
            let part = DeclaredModel {
                name: format!(
                    "{}.vector_estimator{}",
                    declared.name,
                    shape_suffix(shape, rows)
                ),
                path: estimator_path.clone(),
                budget: None,
                host_budget: None,
                positions: 0,
                encoder_role: None,
            };
            let donors: Vec<&tenta_serving::graph::LoadedGraph> = slots
                .iter()
                .filter(|slot| slot.graph == Graph::VectorEstimator)
                .map(|slot| slot.served.graph())
                .collect();
            let attempt = crate::load_graph_at(
                &device,
                &loan,
                &account,
                &part,
                file,
                arguments.backend.realization_id(),
                owner,
                &declaration,
                shape_symbols(shape, rows),
                &donors,
                &arguments.precision,
                None,
                crate::precision::takes_speech_operands(file.class),
            );
            drop(donors);
            match attempt {
                Ok(served) => {
                    batch_variants += 1;
                    slots.push(Slot {
                        graph: Graph::VectorEstimator,
                        shape,
                        batch: rows,
                        served,
                    });
                }
                Err(error) => println!(
                    "tenta voice batch_rows={rows} text={} bucket={} loaded=no reason={error}",
                    shape.text, shape.latent
                ),
            }
        }
    }
    // the estimator's file is not held while the voice serves
    drop(estimator_file);
    let answered = loaded.and_then(|()| {
        let pins = slots
            .iter()
            .map(|slot| {
                (
                    GraphModel::model(&slot.served).to_owned(),
                    GraphModel::current_versions(&slot.served).clone(),
                )
            })
            .collect();
        let front = serve::GraphFront::over(pins, u64::from(serve::GRAPH_SEATS))?;
        let weights: u64 = slots.iter().map(|slot| slot.served.graph().charged()).sum();
        println!(
            "tenta voice model={} bundle={} backend={} graphs={} batch_variants={} styles={} default_style={} default_language={} charged_bytes={} load_ms={} license=OpenRAIL-M",
            declared.name,
            bundle.display(),
            arguments.backend.as_str(),
            slots.len(),
            batch_variants,
            styles.len(),
            default_style,
            default_language.code(),
            weights,
            started.elapsed().as_millis()
        );
        println!(
            "tenta voice license=OpenRAIL-M note=\"the Supertonic-3 weights are used under the OpenRAIL-M license of the bundle (LICENSE); its use restrictions apply to the audio this server makes\""
        );
        let mut model = VoiceModel {
            name: declared.name.clone(),
            slots,
            front,
            account: Arc::clone(&account),
            config: VoiceConfig {
                indexer,
                styles,
                default_style,
                default_language,
                max_chars,
                max_chunks,
            },
            seed: 0,
        };
        let result = if arguments.command == Command::Run {
            serve::speak_once(arguments, &mut model)
        } else {
            serve_voice(arguments, &mut model)
        };
        // the graphs go back through their own sessions below, whatever was answered
        let VoiceModel { slots, .. } = model;
        result.map(|()| slots)
    });
    // Every graph goes back through its own session, whatever was answered.
    let (slots, outcome) = match answered {
        Ok(slots) => (slots, Ok(())),
        Err(error) => (Vec::new(), Err(error)),
    };
    let mut released: io::Result<()> = Ok(());
    for slot in slots {
        let (mut session, graph) = slot.served.into_parts();
        let result = match loan.current() {
            Ok(source) => session.release(&source, graph).map_err(|(_, refusal)| {
                io::Error::other(format!("a graph was not released: {refusal:?}"))
            }),
            Err(refusal) => Err(io::Error::other(format!(
                "the graph source row: {refusal:?}"
            ))),
        };
        if let Err(error) = result {
            released = released.and(Err(error));
        }
    }
    if loan.settle().is_err() {
        released = released.and(Err(io::Error::other(
            "the graph source loan did not settle",
        )));
    }
    if account.refund(pool_charge).is_err() {
        released = released.and(Err(io::Error::other(
            "the CPU worker pool was charged to another account",
        )));
    }
    drop(device);
    outcome.and(released)
}

/// The speech route over the voice, until the request count or the process ends.
fn serve_voice(arguments: &Arguments, model: &mut VoiceModel<'_, '_>) -> io::Result<()> {
    let address = arguments.bind.as_deref().unwrap_or(DEFAULT_BIND);
    let server = tenta_serving::HttpServer::bound(address, tenta_serving::HttpLimits::strict())
        .map_err(serve::refusal_as_io)?
        .with_speech_uploads(tenta_serving::DEFAULT_SPEECH_UPLOAD_BYTES);
    let mut front = serve::GraphFront::over(Vec::new(), 1)?;
    println!(
        "tenta serve address={} routes=\"{} {},GET /v1/models\" entry=tenta-serving::ServingEntry::check_credential composition=voice models=1 requests={}",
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

    fn floats(dims: &[u64], data: &[f32]) -> Tensor {
        Tensor {
            dims: dims.to_vec(),
            data: TensorData::F32(data.to_vec()),
        }
    }

    /// A scratch directory of this test's own, removed when it goes.
    struct Scratch(std::path::PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "tenta-supertonic-road-{name}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("a scratch directory");
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A style file whose every number is `value`.
    fn style_text(value: f32) -> String {
        let row = |width: usize| format!("[{}]", vec![value.to_string(); width].join(","));
        let plane = |rows: usize, width: usize| format!("[{}]", vec![row(width); rows].join(","));
        format!(
            "{{\"style_ttl\":{{\"data\":[{}],\"dims\":[1,50,256]}},\"style_dp\":{{\"data\":[{}],\"dims\":[1,8,16]}}}}",
            plane(50, 256),
            plane(8, 16)
        )
    }

    /// **A bundle's graphs are found by their classes, whatever their files' names** (ADR-0070 extended to `onnx-graph`): the
    /// release's four graphs under other names are a bundle and each is found as its graph; a file under a graph's name that is
    /// another graph (YuNet in the vocoder's place) leaves the class without a file and is refused naming the class and the file;
    /// a bundle of no Supertonic graph takes the road and is refused there; two files of one class are refused, both named. Skipped on a machine without the release under the test models (`supertonic-3`).
    ///
    /// **Mutation.** Find the graphs by their files' names again: the renamed bundle is no bundle and the YuNet one loads YuNet as
    /// its vocoder.
    #[test]
    #[cfg(unix)]
    fn a_bundles_graphs_are_found_by_their_classes() {
        let release = std::path::PathBuf::from(tenta_test_models::path("supertonic-3"));
        if !release.join("onnx/vocoder.onnx").is_file() {
            eprintln!("skipped: supertonic-3 is not under the test models");
            return;
        }
        let account = std::sync::Arc::new(tenta_serving::graph_charges::GraphCharges::new(1 << 40));
        let realization = "cpu";
        let bundle = |name: &str, files: &[(&str, std::path::PathBuf)]| {
            let scratch = Scratch::new(name);
            let onnx = scratch.0.join("onnx");
            std::fs::create_dir_all(&onnx).expect("the onnx directory");
            std::fs::write(onnx.join("unicode_indexer.json"), "[]").expect("an indexer");
            for (file, from) in files {
                std::os::unix::fs::symlink(from, onnx.join(file)).expect("a link");
            }
            scratch
        };
        let declared = |path: &std::path::Path| DeclaredModel {
            name: "voice".to_owned(),
            path: path.to_path_buf(),
            budget: None,
            host_budget: None,
            positions: 0,
            encoder_role: None,
        };
        let graph = |name: &str| release.join(format!("onnx/{name}.onnx"));
        let renamed = bundle(
            "renamed",
            &[
                ("a.onnx", graph("vocoder")),
                ("b.onnx", graph("text_encoder")),
                ("c.onnx", graph("vector_estimator")),
                ("d.onnx", graph("duration_predictor")),
            ],
        );
        assert!(super::is_supertonic_bundle(&renamed.0));
        let found =
            super::bundle_graphs(&declared(&renamed.0), realization, &account).expect("found");
        let onnx = renamed.0.join("onnx");
        assert_eq!(
            found,
            ["d.onnx", "b.onnx", "c.onnx", "a.onnx"].map(|file| onnx.join(file))
        );
        let yunet = std::path::PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../crates/model-runtime/tests/fixtures/models/face_detection_yunet_2023mar.onnx"
        ));
        let misplaced = bundle(
            "misplaced",
            &[
                ("duration_predictor.onnx", graph("duration_predictor")),
                ("text_encoder.onnx", graph("text_encoder")),
                ("vector_estimator.onnx", graph("vector_estimator")),
                ("vocoder.onnx", yunet),
            ],
        );
        let refused = super::bundle_graphs(&declared(&misplaced.0), realization, &account)
            .expect_err("no vocoder")
            .to_string();
        assert_eq!(
            refused,
            "Supertonic bundle `voice` holds no graph of class supertonic-vocoder-1 (its files of no Supertonic class: \
             vocoder.onnx)"
        );
        // a bundle of no Supertonic graph (an unknown revision's) still takes the road, and is refused there by name
        let unknown = bundle(
            "unknown",
            &[(
                "vocoder.onnx",
                std::path::PathBuf::from(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../crates/model-runtime/tests/fixtures/models/face_detection_yunet_2023mar.onnx"
                )),
            )],
        );
        assert!(super::is_supertonic_bundle(&unknown.0));
        let refused = super::bundle_graphs(&declared(&unknown.0), realization, &account)
            .expect_err("no graph of a class")
            .to_string();
        assert!(
            refused.contains("holds no graph of class supertonic-duration-1"),
            "{refused}"
        );
        let twice = bundle(
            "twice",
            &[
                ("duration_predictor.onnx", graph("duration_predictor")),
                ("again.onnx", graph("duration_predictor")),
            ],
        );
        let refused = super::bundle_graphs(&declared(&twice.0), realization, &account)
            .expect_err("two of one class")
            .to_string();
        assert!(
            refused.contains(
                "`again.onnx` and `duration_predictor.onnx` are both of class supertonic-duration-1"
            ),
            "{refused}"
        );
        assert_eq!((account.transient(), account.charged()), (0, 0));
    }

    /// **A bundle speaks with the built-in voice and its own styles, and the built-in voice is the default one.**
    ///
    /// A bundle with no `voice_styles` directory has the built-in voice alone; a bundle's files are voices by their names beside it;
    /// a file named as the built-in voice takes its place; `--voice` moves the default and a name no style carries is refused with the
    /// names there are.
    ///
    /// **Mutations (run):** `read_styles` starting from an empty map: the bare bundle has no voice. `default_voice` answering the
    /// first style of the map when none is written: the default is `F1` beside the bundle's files.
    #[test]
    fn the_built_in_voice_is_every_bundles_and_the_default() {
        let bare = Scratch::new("bare");
        let styles = read_styles(&bare.0).expect("a bundle with no styles directory");
        assert_eq!(styles.keys().collect::<Vec<_>>(), [DEFAULT_VOICE]);
        assert_eq!(
            default_voice(None, &styles).expect("the default"),
            DEFAULT_VOICE
        );

        let bundle = Scratch::new("bundle");
        let directory = bundle.0.join("voice_styles");
        std::fs::create_dir_all(&directory).expect("the styles directory");
        std::fs::write(directory.join("F1.json"), style_text(0.25)).expect("a style");
        std::fs::write(directory.join("M1.json"), style_text(0.5)).expect("a style");
        std::fs::write(directory.join("notes.txt"), "not a style").expect("a note");
        let styles = read_styles(&bundle.0).expect("the bundle's styles");
        assert_eq!(
            styles.keys().map(String::as_str).collect::<Vec<_>>(),
            ["F1", "M1", DEFAULT_VOICE]
        );
        let built_in = styles[DEFAULT_VOICE].clone();
        assert_ne!(built_in, styles["F1"]);
        // the built-in voice has its own pace; a bundle's style is spoken at the model's
        assert_eq!((built_in.pace, styles["F1"].pace), (1.3, 1.0));
        assert_eq!(
            default_voice(None, &styles).expect("the default"),
            DEFAULT_VOICE
        );
        assert_eq!(
            default_voice(Some("M1"), &styles).expect("a written voice"),
            "M1"
        );
        let refused = default_voice(Some("Z9"), &styles).expect_err("an unknown voice");
        let refused = refused.to_string();
        assert!(
            refused.contains("--voice Z9") && refused.contains("F1, M1, jarvis"),
            "{refused}"
        );

        // the operator's own file of the built-in name is the voice of that name
        std::fs::write(
            directory.join(format!("{DEFAULT_VOICE}.json")),
            style_text(0.75),
        )
        .expect("a style");
        let styles = read_styles(&bundle.0).expect("the bundle's styles");
        assert_ne!(styles[DEFAULT_VOICE], built_in);
        assert!(styles[DEFAULT_VOICE].ttl.iter().all(|value| *value == 0.75));

        // a file that is not a style is refused by its name
        std::fs::write(directory.join("broken.json"), "{}").expect("a file");
        let refused = read_styles(&bundle.0)
            .expect_err("a broken style")
            .to_string();
        assert!(refused.contains("broken"), "{refused}");
    }

    /// **A request is read in its own language, else the server's, and a chunk's ids count the language's tag.**
    ///
    /// **Mutations (run):** `prepare` reading every request in the server's language: the request that names `pl` is tagged `na`. A code the
    /// voice has no tag for read as the default: the unknown language is answered instead of refused. The style's pace multiplied into the
    /// request's speed: the built-in voice's speed is not the model's, and `synthesize` would apply the pace twice.
    #[test]
    fn a_request_is_read_in_its_language_or_the_servers() {
        assert_eq!(
            default_language(None).expect("the default"),
            Language::UNNAMED
        );
        assert_eq!(
            default_language(Some("pl")).expect("a written code").code(),
            "pl"
        );
        let refused = default_language(Some("xx"))
            .expect_err("an unknown code")
            .to_string();
        assert!(
            refused.contains("--voice-language xx") && refused.contains("pl, pt"),
            "{refused}"
        );

        // printable ASCII and the acute accent
        let ids: Vec<String> = (0..0x302)
            .map(|at| {
                if (0x20..0x7F).contains(&at) || at == 0x301 {
                    (at + 1).to_string()
                } else {
                    "-1".to_owned()
                }
            })
            .collect();
        let bare = Scratch::new("language");
        let styles = read_styles(&bare.0).expect("the built-in voice");
        let config = VoiceConfig {
            indexer: UnicodeIndexer::parse(&format!("[{}]", ids.join(","))).expect("an indexer"),
            default_style: default_voice(None, &styles).expect("the default"),
            styles,
            default_language: Language::named("en").expect("English"),
            max_chars: 4_096,
            max_chunks: 8,
        };
        let request = |language: Option<&'static str>| VoiceRequest {
            input: Some("Dzie\u{144} dobry."),
            phonemes: None,
            speed: None,
            raw_pcm: false,
            seed: Some(1),
            voice: None,
            language,
            steps: None,
            reference: None,
        };
        let mut counter = 0;
        let read = |language, counter: &mut u64| config.prepare(&request(language), counter);
        let plain = read(None, &mut counter).expect("the server's");
        assert_eq!(plain.language.code(), "en");
        // a request's speed is the model's whatever the style's own pace is (`synthesize` applies the style's), and a request's `speed` over it
        assert_eq!(plain.speed, DEFAULT_SPEED);
        let hurried = config
            .prepare(
                &VoiceRequest {
                    speed: Some(2.0),
                    ..request(None)
                },
                &mut counter,
            )
            .expect("a request's speed");
        assert_eq!(hurried.speed, DEFAULT_SPEED * 2.0);
        let polish = read(Some("pl"), &mut counter).expect("the request's");
        assert_eq!(polish.language.code(), "pl");
        assert_eq!(polish.chunks, ["Dzie\u{144} dobry."]);
        // the chunk is the tag, the text decomposed (the letter and its accent are two ids) and nothing dropped
        assert_eq!(
            tenta_serving::tts::supertonic::id_count(
                &config.indexer,
                &polish.chunks[0],
                polish.language
            ),
            "<pl>Dzien\u{301} dobry.</pl>".chars().count()
        );
        assert!(matches!(
            read(Some("xx"), &mut counter),
            Err(ServingRefusal::Speech {
                code: SpeechCode::LanguageUnknown
            })
        ));
        assert!(matches!(
            read(Some("PL"), &mut counter),
            Err(ServingRefusal::Speech {
                code: SpeechCode::LanguageUnknown
            })
        ));
    }

    /// **Two calls' inputs stack into one call's of two rows, port by port, each row the call it was**, and the output splits back into the rows' own.
    ///
    /// **Mutation caught:** rows interleaved instead of joined along the first axis, the first axis left at one, or a port dropped.
    #[test]
    fn two_calls_stack_into_two_rows_and_split_back() {
        let first = [
            floats(&[1, 2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            floats(&[1], &[0.0]),
            Tensor {
                dims: vec![1, 2],
                data: TensorData::I64(vec![7, 8]),
            },
        ];
        let second = [
            floats(&[1, 2, 3], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
            floats(&[1], &[4.0]),
            Tensor {
                dims: vec![1, 2],
                data: TensorData::I64(vec![9, 10]),
            },
        ];
        let stacked = stack(&[&first, &second]);
        assert_eq!(stacked.len(), 3);
        assert_eq!(stacked[0].dims, vec![2, 2, 3]);
        assert_eq!(
            stacked[0].data,
            TensorData::F32(vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0
            ])
        );
        assert_eq!(stacked[1].dims, vec![2]);
        assert_eq!(stacked[1].data, TensorData::F32(vec![0.0, 4.0]));
        assert_eq!(stacked[2].dims, vec![2, 2]);
        assert_eq!(stacked[2].data, TensorData::I64(vec![7, 8, 9, 10]));
        let rows = unstack(&[1.0, 2.0, 3.0, 4.0], 2).expect("divides");
        assert_eq!(rows, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        assert!(unstack(&[1.0, 2.0, 3.0], 2).is_none());
        assert!(unstack(&[1.0], 0).is_none());
    }
}
