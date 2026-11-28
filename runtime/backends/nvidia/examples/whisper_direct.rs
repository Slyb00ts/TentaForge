// =============================================================================
// File: whisper_direct.rs
// Description: The Whisper engine on a card against the retained TF-P02-081 oracles: the pinned base GGML file through
//              TF-P02-090's reader and the host's artifact builder, the HF processor's JFK log-mel through the encoder
//              against the HF F32 encoder output, and a greedy decode of the four-token prompt against whisper.cpp's
//              tokens.
// Example: cargo run --release -p tenta-backend-nvidia --example whisper_direct -- ~/models/whisper/ggml-base.bin
// =============================================================================

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_lines, clippy::chunks_exact_to_as_chunks)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::path::PathBuf;
    use tenta_backend_nvidia::{
        driver::Driver,
        engine::{EngineError, StepRow},
        whisper::{NvidiaWhisperEngine, NvidiaWhisperShape, WhisperMatrix, WhisperTensors},
    };
    use tenta_model_formats::{
        WhisperGgmlConstruction, WhisperGgmlInput, WhisperGgmlLimits, WhisperGgmlOutcome,
    };

    struct Source<'a> {
        metadata: &'a tenta_execution_artifact::ResidentMetadata,
        weights: &'a [u8],
        constants: &'a [u8],
    }
    impl Source<'_> {
        fn find(
            &self,
            name: &str,
        ) -> Result<(&tenta_execution_artifact::ResidentMetadataSource, &[u8]), EngineError>
        {
            let s = self
                .metadata
                .sources
                .iter()
                .find(|s| s.name == name)
                .ok_or_else(|| EngineError(format!("no tensor {name}")))?;
            let span = if s.destination_span == 0 {
                self.weights
            } else {
                self.constants
            };
            let at = s.destination_offset as usize;
            Ok((s, &span[at..at + s.destination_length as usize]))
        }
    }
    impl WhisperTensors for Source<'_> {
        fn matrix(&mut self, name: &str) -> Result<WhisperMatrix, EngineError> {
            let (s, bytes) = self.find(name)?;
            if s.destination_encoding != 2 {
                return Err(EngineError(format!("{name} is not half precision")));
            }
            let dims = &s.source_dimensions;
            Ok(WhisperMatrix {
                rows: *dims
                    .last()
                    .ok_or_else(|| EngineError("no dimensions".into()))?
                    as usize,
                columns: dims[..dims.len() - 1].iter().product::<u64>() as usize,
                bytes: bytes.to_vec(),
            })
        }
        fn vector(&mut self, name: &str) -> Result<Vec<u8>, EngineError> {
            let (s, bytes) = self.find(name)?;
            if s.destination_encoding != 0 {
                return Err(EngineError(format!("{name} is not f32")));
            }
            Ok(bytes.to_vec())
        }
    }

    fn gunzip(path: &std::path::Path) -> Vec<u8> {
        let bytes = std::fs::read(path).expect("the gzip file");
        let flags = bytes[3];
        let mut at = 10;
        if flags & 4 != 0 {
            at += 2 + usize::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
        }
        for flag in [8, 16] {
            if flags & flag != 0 {
                at += bytes[at..]
                    .iter()
                    .position(|b| *b == 0)
                    .expect("terminated")
                    + 1;
            }
        }
        if flags & 2 != 0 {
            at += 2;
        }
        miniz_oxide::inflate::decompress_to_vec(&bytes[at..bytes.len() - 8]).expect("inflated")
    }
    let f32s = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let path = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| tenta_test_models::path("whisper/ggml-base.bin").into()),
    );
    let evidence = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../evidence/TF-P02-081");
    let mut construction = WhisperGgmlConstruction::<std::fs::File>::holding(
        WhisperGgmlInput::Path { path: path.clone() },
        WhisperGgmlLimits::default(),
    );
    construction.read().expect("the reader completes");
    let WhisperGgmlOutcome::Ready(ready) = construction.into_ready() else {
        panic!("the reader did not complete");
    };
    let binding = tenta_execution_artifact::BindingSchemaExpectation {
        id: "decode-v1".to_owned(),
        version: 1,
        hash: tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::new("binding-schema", 1).expect("schema"),
            [3; 32],
        ),
    };
    let mut file = std::fs::File::open(&path)?;
    let artifact =
        tenta_serving::whisper_artifact::whisper_artifact(ready.source(), &mut file, &binding)
            .expect("the artifact");
    let bytes = std::fs::read(&path)?;
    let spans = &artifact.manifest.spans;
    let mut weights = vec![0u8; spans[0].length as usize];
    let mut constants = vec![0u8; spans[1].length as usize];
    for source in &artifact.metadata.sources {
        let from = source.source_byte_offset as usize;
        let payload = &bytes[from..from + source.source_byte_length as usize];
        let to = source.destination_offset as usize;
        let span = if source.destination_span == 0 {
            &mut weights
        } else {
            &mut constants
        };
        span[to..to + payload.len()].copy_from_slice(payload);
    }
    let speech = artifact.metadata.speech.as_ref().expect("speech block");
    let shape = NvidiaWhisperShape {
        vocabulary: speech.vocabulary as usize,
        audio_context: speech.audio_context as usize,
        audio_state: speech.audio_state as usize,
        audio_heads: speech.audio_heads as usize,
        audio_layers: speech.audio_layers as usize,
        text_context: speech.text_context as usize,
        text_state: speech.text_state as usize,
        text_heads: speech.text_heads as usize,
        text_layers: speech.text_layers as usize,
        mel_bins: speech.mel_bins as usize,
    };
    println!("shape {shape:?}");
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let started = std::time::Instant::now();
    let mut engine = NvidiaWhisperEngine::from_tensors(
        &card,
        shape,
        &mut Source {
            metadata: &artifact.metadata,
            weights: &weights,
            constants: &constants,
        },
        2,
        64,
    )?;
    println!("loaded in {:.2} s", started.elapsed().as_secs_f64());

    let mel = f32s(&gunzip(
        &evidence.join("hf-reference-readiness-20261008/jfk-11s-logmel-f32le.bin.gz"),
    ));
    let hf = f32s(&gunzip(
        &evidence.join("hf-reference-readiness-20261008/jfk-encoder-f32le.bin.gz"),
    ));
    if mel.len() != shape.mel_bins * 3000 || hf.len() != shape.audio_context * shape.audio_state {
        println!("(the retained oracles are for the base model: skipping the encoder comparison)");
    } else {
        let started = std::time::Instant::now();
        engine.encode_features(0, shape.mel_bins, 3000, &mel)?;
        println!(
            "encode_features: {:.1} ms",
            started.elapsed().as_secs_f64() * 1e3
        );
        let started = std::time::Instant::now();
        engine.drop_cross(0).map_err(|e| format!("{e:?}"))?;
        engine.encode_features(0, shape.mel_bins, 3000, &mel)?;
        println!(
            "encode_features (warm): {:.1} ms",
            started.elapsed().as_secs_f64() * 1e3
        );
        let got = engine.read_encoder_output()?;
        let worst = got
            .iter()
            .zip(&hf)
            .map(|(a, b)| f64::from((a - b).abs()))
            .fold(0.0, f64::max);
        let rms_diff = (got
            .iter()
            .zip(&hf)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / hf.len() as f64)
            .sqrt();
        let rms = (hf.iter().map(|b| f64::from(*b).powi(2)).sum::<f64>() / hf.len() as f64).sqrt();
        println!(
            "encoder vs HF: worst |diff| {worst:.5}, rms diff {rms_diff:.6}, oracle rms {rms:.4}, relative rms {:.3e}",
            rms_diff / rms
        );
    }

    // greedy decode on seat 0 over the retained window (base only)
    if mel.len() == shape.mel_bins * 3000 {
        if !engine.has_cross(0) {
            engine.encode_features(0, shape.mel_bins, 3000, &mel)?;
        }
        let prompt = [50258u32, 50259, 50359, 50363];
        let rows: Vec<StepRow> = prompt
            .iter()
            .enumerate()
            .map(|(i, t)| StepRow {
                slot: 0,
                token: *t,
                position: i as u32,
            })
            .collect();
        let started = std::time::Instant::now();
        engine
            .step(&rows, prompt.len())
            .map_err(|e| format!("{e:?}"))?;
        let argmax = |logits: &[f32]| -> u32 {
            logits
                .iter()
                .enumerate()
                .fold(
                    (0usize, f32::MIN),
                    |(bi, bv), (i, v)| if *v > bv { (i, *v) } else { (bi, bv) },
                )
                .0 as u32
        };
        let mut tokens = vec![argmax(&engine.logits(prompt.len() - 1)?)];
        let mut position = prompt.len() as u32;
        let mut step_times = Vec::new();
        while tokens.len() < 40 && *tokens.last().expect("a token") != 50257 {
            let t0 = std::time::Instant::now();
            engine
                .step(
                    &[StepRow {
                        slot: 0,
                        token: *tokens.last().expect("a token"),
                        position,
                    }],
                    1,
                )
                .map_err(|e| format!("{e:?}"))?;
            tokens.push(argmax(&engine.logits(0)?));
            step_times.push(t0.elapsed().as_secs_f64() * 1e3);
            position += 1;
        }
        println!(
            "prompt + {} decode steps: {:.1} ms total, median step {:.2} ms",
            tokens.len(),
            started.elapsed().as_secs_f64() * 1e3,
            {
                let mut s = step_times.clone();
                s.sort_by(f64::total_cmp);
                s.get(s.len() / 2).copied().unwrap_or(0.0)
            }
        );
        println!("tokens {tokens:?}");
        let expected = [
            400u32, 370, 452, 7177, 6280, 11, 1029, 406, 437, 428, 1941, 393, 360, 337, 291, 11,
            1029, 437, 291, 393, 360, 337, 428, 1941, 13,
        ];
        if shape.mel_bins == 80 {
            println!(
                "matches whisper.cpp's 25 content tokens: {}",
                tokens.len() > 25 && tokens[..25] == expected
            );
        }
    }
    // the host's window and decoding loops over this engine, when a clip is named
    if let Some(wav) = std::env::args().nth(2) {
        struct Backend<'a> {
            engine: &'a mut NvidiaWhisperEngine,
            position: u32,
            encode_seconds: f64,
            decode_seconds: f64,
            calls: usize,
        }
        impl tenta_whisper::transcribe::SpeechBackend for Backend<'_> {
            type Error = String;
            fn encode(&mut self, mel: &[f32]) -> Result<(), String> {
                let started = std::time::Instant::now();
                self.engine.drop_cross(0).map_err(|e| e.to_string())?;
                let s = *self.engine.shape();
                self.engine
                    .encode_features(0, s.mel_bins, s.frames(), mel)
                    .map_err(|e| e.to_string())?;
                self.encode_seconds += started.elapsed().as_secs_f64();
                Ok(())
            }
            fn reset_decoder(&mut self) -> Result<(), String> {
                self.position = 0;
                Ok(())
            }
            fn feed(&mut self, tokens: &[u32], rows: &[usize]) -> Result<Vec<Vec<f32>>, String> {
                let started = std::time::Instant::now();
                let mut answer = Vec::new();
                let chunked = rows == [tokens.len() - 1];
                if chunked {
                    let steps: Vec<StepRow> = tokens
                        .iter()
                        .enumerate()
                        .map(|(i, t)| StepRow {
                            slot: 0,
                            token: *t,
                            position: self.position + i as u32,
                        })
                        .collect();
                    self.engine
                        .step(&steps, tokens.len())
                        .map_err(|e| e.to_string())?;
                    answer.push(
                        self.engine
                            .logits(tokens.len() - 1)
                            .map_err(|e| format!("{e:?}"))?,
                    );
                } else {
                    for (i, t) in tokens.iter().enumerate() {
                        self.engine
                            .step(
                                &[StepRow {
                                    slot: 0,
                                    token: *t,
                                    position: self.position + i as u32,
                                }],
                                1,
                            )
                            .map_err(|e| e.to_string())?;
                        if rows.contains(&i) {
                            answer.push(self.engine.logits(0).map_err(|e| format!("{e:?}"))?);
                        }
                    }
                }
                self.position += tokens.len() as u32;
                self.decode_seconds += started.elapsed().as_secs_f64();
                self.calls += 1;
                Ok(answer)
            }
        }
        struct Text<'a>(&'a [Vec<u8>]);
        impl tenta_whisper::transcribe::TextCodec for Text<'_> {
            fn decode(&self, tokens: &[u32]) -> String {
                let bytes: Vec<u8> = tokens
                    .iter()
                    .filter_map(|t| self.0.get(*t as usize))
                    .flatten()
                    .copied()
                    .collect();
                String::from_utf8_lossy(&bytes).into_owned()
            }
            fn compressed_len(&self, bytes: &[u8]) -> usize {
                miniz_oxide::deflate::compress_to_vec_zlib(bytes, 6).len()
            }
        }
        let samples =
            tenta_audio::to_16k_mono(&std::fs::read(&wav)?, &tenta_audio::wav::Limits::default())
                .map_err(|e| format!("{e:?}"))?;
        let mut padded = samples.clone();
        padded.extend(std::iter::repeat_n(0.0, tenta_audio::mel::WINDOW_SAMPLES));
        let bank =
            tenta_audio::mel::MelBank::new(shape.mel_bins).ok_or("a mel bank of this many bins")?;
        let started = std::time::Instant::now();
        let spectrogram = tenta_audio::mel::Spectrogram::compute(&bank, &padded);
        let mel_seconds = started.elapsed().as_secs_f64();
        let layout = tenta_whisper::TokenLayout::from_vocab_size(shape.vocabulary)
            .map_err(|e| format!("{e:?}"))?;
        let mut options =
            tenta_whisper::transcribe::TranscribeOptions::defaults(&layout, vec![220, layout.eot]);
        options.language = Some("en".to_owned());
        options.timestamps = false;
        let mut backend = Backend {
            engine: &mut engine,
            position: 0,
            encode_seconds: 0.0,
            decode_seconds: 0.0,
            calls: 0,
        };
        let text = Text(&speech.vocabulary_entries);
        let mut draw = || 0.5_f32;
        let started = std::time::Instant::now();
        let transcript = tenta_whisper::transcribe::transcribe(
            &mut backend,
            &text,
            &layout,
            &spectrogram,
            samples.len() / 160,
            &options,
            &mut draw,
        )
        .map_err(|e| format!("{e:?}"))?;
        let total = started.elapsed().as_secs_f64() + mel_seconds;
        let seconds = samples.len() as f64 / 16_000.0;
        println!("transcript: {:?}", transcript.text());
        let tokens: Vec<u32> = transcript
            .segments
            .iter()
            .flat_map(|s| s.tokens.iter().copied())
            .collect();
        println!("tokens: {tokens:?}");
        println!(
            "mel {mel_seconds:.3} s, encoder {:.3} s, decoder {:.3} s over {} calls, whole {total:.3} s for {seconds:.1} s of audio: real-time factor {:.4}",
            backend.encode_seconds,
            backend.decode_seconds,
            backend.calls,
            total / seconds
        );
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
