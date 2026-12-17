// =============================================================================
// File: whisper_bench.rs
// Description: Device-level Whisper measurement on a card: N seats, each with its own encoded window and decoder, stepped
//              in lockstep through the engine behind the speech words; encode, prompt and decode times and the real-time
//              factor. Not an HTTP measurement.
// Example: cargo run --release -p tenta-backend-nvidia --example whisper_bench -- <ggml> <wav> [seats] [runs]
//          WB_PICK=1 takes the decode picks on the card (no logits cross), WB_PICK=check also compares them with the host's, WB_PICK=bulk reads the rows in one copy.
//          WB_PROBE=1 checks one batched decode step of two seats against each seat alone (logits bit for bit).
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

    let path = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| tenta_test_models::path("whisper/ggml-base.bin").into()),
    );
    let wav = std::env::args().nth(2).ok_or("a wav file")?;
    let seats: usize = std::env::args()
        .nth(3)
        .map_or(1, |s| s.parse().expect("a seat count"));
    let runs: usize = std::env::args()
        .nth(4)
        .map_or(3, |s| s.parse().expect("a run count"));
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
        seats,
        64,
    )?;
    println!("loaded in {:.2} s", started.elapsed().as_secs_f64());
    let samples =
        tenta_audio::to_16k_mono(&std::fs::read(&wav)?, &tenta_audio::wav::Limits::default())
            .map_err(|e| format!("{e:?}"))?;
    let seconds = samples.len() as f64 / 16_000.0;
    let mut padded = samples.clone();
    padded.extend(std::iter::repeat_n(0.0, tenta_audio::mel::WINDOW_SAMPLES));
    let bank =
        tenta_audio::mel::MelBank::new(shape.mel_bins).ok_or("a mel bank of this many bins")?;
    let started = std::time::Instant::now();
    let spectrogram = tenta_audio::mel::Spectrogram::compute(&bank, &padded);
    let mel_ms = started.elapsed().as_secs_f64() * 1e3;
    let window = spectrogram.window(0);
    let layout = tenta_whisper::TokenLayout::from_vocab_size(shape.vocabulary)
        .map_err(|e| format!("{e:?}"))?;
    let prompt = [
        layout.sot,
        layout.sot + 1,
        layout.transcribe,
        layout.no_timestamps,
    ];
    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |(bi, bv), (i, v)| {
                    if *v > bv { (i, *v) } else { (bi, bv) }
                },
            )
            .0 as u32
    };
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };

    if std::env::var_os("WB_PROBE").is_some() {
        for s in 0..seats {
            engine.encode_features(s, shape.mel_bins, shape.frames(), &window)?;
            let rows: Vec<StepRow> = prompt
                .iter()
                .enumerate()
                .map(|(i, t)| StepRow {
                    slot: s as u32,
                    token: *t,
                    position: i as u32,
                })
                .collect();
            engine
                .step(&rows, prompt.len())
                .map_err(|e| format!("{e:?}"))?;
        }
        let diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max)
        };
        let one = |slot: u32| StepRow {
            slot,
            token: 400,
            position: 4,
        };
        engine.step(&[one(0)], 1).map_err(|e| format!("{e:?}"))?;
        let alone0 = engine.logits(0)?;
        engine.step(&[one(1)], 1).map_err(|e| format!("{e:?}"))?;
        let alone1 = engine.logits(0)?;
        println!(
            "alone: seat0 vs seat1 max diff {:.3e}",
            diff(&alone0, &alone1)
        );
        engine
            .step(&[one(0), one(1)], 1)
            .map_err(|e| format!("{e:?}"))?;
        println!(
            "batch [0,1]: row0 vs alone0 {:.3e}, row1 vs alone1 {:.3e}",
            diff(&engine.logits(0)?, &alone0),
            diff(&engine.logits(1)?, &alone1)
        );
        engine
            .step(&[one(1), one(0)], 1)
            .map_err(|e| format!("{e:?}"))?;
        println!(
            "batch [1,0]: row0 vs alone1 {:.3e}, row1 vs alone0 {:.3e}",
            diff(&engine.logits(0)?, &alone1),
            diff(&engine.logits(1)?, &alone0)
        );
        engine
            .step(&[one(0), one(0)], 1)
            .map_err(|e| format!("{e:?}"))?;
        println!(
            "batch [0,0]: row0 vs alone0 {:.3e}, row1 vs alone0 {:.3e}",
            diff(&engine.logits(0)?, &alone0),
            diff(&engine.logits(1)?, &alone0)
        );
        return Ok(());
    }
    println!("seats {seats}, clip {seconds:.2} s, log-mel on the host {mel_ms:.1} ms");
    let pick_mode = std::env::var("WB_PICK").ok();
    let mut first_tokens: Option<Vec<u32>> = None;
    // FNV-1a over the bits of every logits row the first measured run reads: equal hashes mean bit-equal logits
    let mut logits_hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |hash_it: bool, logits: &[f32]| {
        if hash_it {
            for v in logits {
                for b in v.to_bits().to_le_bytes() {
                    logits_hash = (logits_hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
    };
    let mut encode_one = Vec::new();
    let mut encode_all = Vec::new();
    let mut prefill_all = Vec::new();
    let mut decode_wall = Vec::new();
    let mut decode_steps = Vec::new();
    let mut step_only = Vec::new();
    for run in 0..=runs {
        for s in 0..seats {
            if engine.has_cross(s) {
                engine.drop_cross(s).map_err(|e| format!("{e:?}"))?;
            }
        }
        let t_all = std::time::Instant::now();
        for s in 0..seats {
            let t = std::time::Instant::now();
            engine.encode_features(s, shape.mel_bins, shape.frames(), &window)?;
            if s == 0 {
                encode_one.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let enc_all_ms = t_all.elapsed().as_secs_f64() * 1e3;
        let t_pre = std::time::Instant::now();
        let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); seats];
        for (s, seat_tokens) in tokens.iter_mut().enumerate() {
            let rows: Vec<StepRow> = prompt
                .iter()
                .enumerate()
                .map(|(i, t)| StepRow {
                    slot: s as u32,
                    token: *t,
                    position: i as u32,
                })
                .collect();
            engine
                .step(&rows, prompt.len())
                .map_err(|e| format!("{e:?}"))?;
            let logits = engine.logits(prompt.len() - 1)?;
            mix(run == 1, &logits);
            seat_tokens.push(argmax(&logits));
        }
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
        let t_dec = std::time::Instant::now();
        let mut steps = 0usize;
        let mut step_seconds = 0.0;
        let mut positions = vec![prompt.len() as u32; seats];
        loop {
            let live: Vec<usize> = (0..seats)
                .filter(|s| {
                    *tokens[*s].last().expect("a token") != layout.eot && tokens[*s].len() < 120
                })
                .collect();
            if live.is_empty() {
                break;
            }
            let rows: Vec<StepRow> = live
                .iter()
                .map(|s| StepRow {
                    slot: *s as u32,
                    token: *tokens[*s].last().expect("a token"),
                    position: positions[*s],
                })
                .collect();
            let t = std::time::Instant::now();
            engine.step(&rows, 1).map_err(|e| format!("{e:?}"))?;
            step_seconds += t.elapsed().as_secs_f64();
            // WB_PICK=1: the card makes the picks and no logits cross; WB_PICK=check also reads them and compares
            let picks = if matches!(pick_mode.as_deref(), Some("1" | "check")) {
                Some(engine.greedy_picks(rows.len())?)
            } else {
                None
            };
            let bulk = if pick_mode.as_deref() == Some("bulk") {
                let mut all = vec![vec![0f32; shape.vocabulary]; rows.len()];
                let mut destinations: Vec<&mut [f32]> =
                    all.iter_mut().map(Vec::as_mut_slice).collect();
                engine.logits_into(&mut destinations)?;
                Some(all)
            } else {
                None
            };
            for (row, s) in live.iter().enumerate() {
                let next = if let Some(picks) = &picks {
                    if pick_mode.as_deref() == Some("check") {
                        let logits = engine.logits(row)?;
                        assert_eq!(argmax(&logits), picks[row][0], "the card's pick differs");
                    }
                    tenta_device::plugin::repr::GreedyPickRepr::of_words(picks[row])
                        .chosen()
                        .ok_or(
                            "a row holds no number above negative infinity, so it selects no token",
                        )?
                } else if let Some(all) = &bulk {
                    mix(run == 1, &all[row]);
                    argmax(&all[row])
                } else {
                    let logits = engine.logits(row)?;
                    mix(run == 1, &logits);
                    argmax(&logits)
                };
                tokens[*s].push(next);
            }
            steps += live.len();
            for s in &live {
                positions[*s] += 1;
            }
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        for s in 1..seats {
            assert_eq!(tokens[s], tokens[0], "seat {s} differs from seat 0");
        }
        match &first_tokens {
            None => first_tokens = Some(tokens[0].clone()),
            Some(f) => assert_eq!(f, &tokens[0], "run {run} differs"),
        }
        let rounds = tokens[0].len() - 1;
        println!(
            "run {run}{}: encode seat0 {:.1} ms, encode all {enc_all_ms:.1} ms, prompt all {pre_ms:.1} ms, decode {dec_ms:.1} ms ({steps} seat-steps in {rounds} rounds, device steps {:.1} ms)",
            if run == 0 { " (cold)" } else { "" },
            encode_one.last().copied().unwrap_or(0.0),
            step_seconds * 1e3,
        );
        if run > 0 {
            encode_all.push(enc_all_ms);
            prefill_all.push(pre_ms);
            decode_wall.push(dec_ms);
            decode_steps.push(steps as f64);
            step_only.push(step_seconds * 1e3);
        }
    }
    let tokens = first_tokens.expect("tokens");
    println!("tokens ({}): {tokens:?}", tokens.len());
    println!("LOGITS-HASH {logits_hash:016x}");
    let mut e1: Vec<f64> = encode_one[1..].to_vec();
    let (e1_min, e1_max) = (
        e1.iter().copied().fold(f64::MAX, f64::min),
        e1.iter().copied().fold(0.0, f64::max),
    );
    let e1m = median(&mut e1);
    let ea = median(&mut encode_all.clone());
    let pa = median(&mut prefill_all.clone());
    let dw = median(&mut decode_wall.clone());
    let so = median(&mut step_only.clone());
    let steps = decode_steps[0];
    let whole = (ea + pa + dw) / 1e3;
    println!(
        "SUMMARY seats {seats}: encode one window median {e1m:.1} ms (min {e1_min:.1}, max {e1_max:.1}); encode {seats} windows {ea:.1} ms; prompt {pa:.1} ms; decode wall {dw:.1} ms = {:.0} seat-steps/s ({:.0} steps/s on the device alone); whole {whole:.3} s for {} s of audio: real-time factor {:.4}",
        steps / (dw / 1e3),
        steps / (so / 1e3),
        seconds * seats as f64,
        whole / (seconds * seats as f64),
    );
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
