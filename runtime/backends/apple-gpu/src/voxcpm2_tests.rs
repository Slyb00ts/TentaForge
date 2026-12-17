// =============================================================================
// File: voxcpm2_tests.rs
// Description: The Metal VoxCPM2 engine against the CPU oracle on the Polish station sentence, a row's patch alone and beside others, and the round's time.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu voxcpm2 -- --ignored --nocapture --test-threads 1
// =============================================================================

//! **Ignored, and loud when an input is missing.** `voxcpm2/voxcpm2-q8_0.gguf` is the catalogue's pinned release (the
//! engine downloads it), `voxcpm2/reference/cpu-float32/text.pl03-station.s1234.json` upstream's dump on the CPU.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use crate::device::{MetalBuffer, MetalDevice};
use crate::device_tests::open;
use crate::voxcpm2::{
    PlaneAt, PlaneForm, VoxDims, VoxEngine, VoxRequest, VoxRoom, VoxRow, VoxStack,
};
use tenta_tts::voxcpm2::flow;
use tenta_tts::voxcpm2::layout::{SpeechPrompt, Voice};
use tenta_voxcpm2::oracle::{FlowRequest, Oracle};
use tenta_voxcpm2::reference::{ReferenceCase, error, frame_major};
use tenta_voxcpm2::resident::{GROUP_SHIFT, ResidentArena, ResidentForm};
use tenta_voxcpm2::shape::{StackShape, VoxShape};
use tenta_voxcpm2::weights::GgufTensors;

fn release() -> &'static Path {
    Path::new(tenta_test_models::cached("voxcpm2/voxcpm2-q8_0.gguf"))
}

fn station() -> ReferenceCase {
    ReferenceCase::read(Path::new(tenta_test_models::path(
        "voxcpm2/reference/cpu-float32/text.pl03-station.s1234.json",
    )))
    .expect("upstream's dump of the station sentence")
}

fn stack(shape: &StackShape) -> VoxStack {
    VoxStack {
        stem: shape.stem.to_owned(),
        layers: shape.layers,
        width: shape.width,
        heads: shape.heads,
        kv_heads: shape.kv_heads,
        head_dim: shape.head_dim,
        ffn: shape.ffn,
        eps: shape.eps,
        rope: shape.rope,
    }
}

fn dims(shape: &VoxShape) -> VoxDims {
    VoxDims {
        vocab: shape.vocab,
        base: stack(&shape.base_lm),
        residual: stack(&shape.residual_lm),
        encoder: stack(&shape.encoder),
        dit: stack(&shape.dit),
        latent: shape.latent_width,
        frames: shape.patch_frames,
        fsq: shape.fsq_latent,
        fsq_scale: shape.fsq_scale,
        rope_theta: shape.rope_theta,
        vae: shape.vae.clone(),
        encoder_dim: shape.vae_encoder_dim,
        encoder_rates: shape.vae_encoder_rates.clone(),
        sr_bucket: shape.sr_bucket(),
        sr_buckets: shape.sr_boundaries.len() + 1,
        max_positions: shape.max_length,
    }
}

/// The engine over the release's resident arena.
fn engine(device: &MetalDevice, room: VoxRoom) -> (VoxShape, VoxEngine) {
    let mut file = GgufTensors::open(release()).expect("the release");
    let shape = VoxShape::of_gguf(file.header()).expect("its shape");
    let arena = ResidentArena::of_gguf(&mut file).expect("its arena");
    let mut buffer: MetalBuffer = device
        .allocate(arena.bytes.len())
        .expect("the arena's memory");
    buffer.as_bytes_mut().copy_from_slice(&arena.bytes);
    let planes: BTreeMap<String, PlaneAt> = arena
        .planes
        .iter()
        .map(|plane| {
            let form = match plane.form {
                ResidentForm::Q8Step => PlaneForm::Q8Step { shift: GROUP_SHIFT },
                ResidentForm::Q8_0 => PlaneForm::Q8_0,
                ResidentForm::F16 => PlaneForm::F16,
                ResidentForm::F32 => PlaneForm::F32,
            };
            let at = PlaneAt {
                offset: plane.offset,
                bytes: plane.bytes,
                form,
                rows: plane.rows,
                cols: plane.cols,
            };
            (plane.name.clone(), at)
        })
        .collect();
    let started = Instant::now();
    let engine = VoxEngine::new(device, dims(&shape), buffer, &planes, room).expect("the engine");
    eprintln!("engine built in {:.2} s", started.elapsed().as_secs_f64());
    (shape, engine)
}

/// A patch's noise, frame-major (the oracle draws it channel-major, upstream's `(latent, frames)`).
fn noise(shape: &VoxShape, seed: u64, patch: u32) -> Vec<f32> {
    let (latent, frames) = (shape.latent_width, shape.patch_frames);
    let mut channel_major = vec![0.0; latent * frames];
    flow::patch_noise(seed, patch, &mut channel_major);
    (0..latent * frames)
        .map(|e| channel_major[(e % latent) * frames + e / latent])
        .collect()
}

fn request(shape: &VoxShape, ids: usize) -> (FlowRequest, VoxRequest) {
    let flow_request = FlowRequest {
        seed: 1234,
        cfg: flow::DEFAULT_CFG,
        steps: flow::DEFAULT_STEPS,
        min_patches: flow::DEFAULT_MIN_PATCHES,
        max_patches: flow::max_patches(ids, shape.max_length as u32),
    };
    let request = VoxRequest {
        walk: flow::schedule(flow_request.steps),
        cfg: flow_request.cfg,
        min_patches: flow_request.min_patches,
        max_patches: flow_request.max_patches,
    };
    (flow_request, request)
}

#[test]
#[ignore = "reads the voxcpm2 release and upstream's dump; runs on the Apple GPU"]
fn voxcpm2_follows_the_oracle_on_the_station_sentence() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine) = engine(
        device,
        VoxRoom {
            seats: 4,
            positions: 512,
        },
    );
    let oracle = Oracle::load(release()).expect("the oracle");
    let case = station();
    let ids = case.ids();
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let (flow_request, request) = request(&shape, ids.len());
    let mut seat = oracle
        .prefill(&prompt, &flow_request)
        .expect("the oracle's seat");
    let slot = engine.acquire().expect("a seat");
    let started = Instant::now();
    engine
        .prefill(device, slot, &prompt, &request)
        .expect("the prompt's pass");
    eprintln!(
        "prompt of {} positions in {:.1} ms",
        prompt.positions.len(),
        started.elapsed().as_secs_f64() * 1e3
    );
    let (lm, residual) = engine.hidden_rows(slot).expect("the rows");
    let (lm_error, residual_error) = (
        error(&lm, seat.lm_hidden()),
        error(&residual, seat.residual_hidden()),
    );
    eprintln!("prompt rows: base {lm_error:.2e}, residual {residual_error:.2e}");
    assert!(lm_error < 2e-2 && residual_error < 2e-2);

    let mut gpu_patches = 0_u32;
    let mut oracle_patches = 0_u32;
    let mut oracle_done = false;
    let mut times = Vec::new();
    loop {
        let x = noise(&shape, flow_request.seed, gpu_patches);
        let started = Instant::now();
        let out = engine
            .step(
                device,
                &[VoxRow {
                    seat: slot,
                    noise: &x,
                }],
            )
            .expect("a round")
            .remove(0);
        times.push(started.elapsed().as_secs_f64());
        let reference = if oracle_done {
            None
        } else {
            oracle.step(&mut seat)
        };
        if let Some(reference) = &reference {
            oracle_patches += 1;
            oracle_done = reference.stop;
            let (latent_error, sample_error) = (
                error(&out.latents, &reference.latents),
                error(&out.samples, &reference.samples),
            );
            eprintln!(
                "patch {gpu_patches}: latents {latent_error:.2e}, samples {sample_error:.2e}, stop {:?} against {:?}",
                out.stop_logits, reference.stop_logits
            );
            if gpu_patches == 0 {
                assert!(
                    latent_error < 3e-2 && sample_error < 5e-2,
                    "the first patch"
                );
            }
        }
        gpu_patches += 1;
        if out.stop {
            break;
        }
        assert!(gpu_patches < 200, "the request never stopped");
    }
    while !oracle_done {
        match oracle.step(&mut seat) {
            Some(patch) => {
                oracle_patches += 1;
                oracle_done = patch.stop;
            }
            None => break,
        }
    }
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    eprintln!(
        "{gpu_patches} patches against the oracle's {oracle_patches}; a round {:.1} ms on average, real-time factor {:.3}",
        mean * 1e3,
        mean / 0.16
    );
    assert!(gpu_patches.abs_diff(oracle_patches) <= 2);
}

#[test]
#[ignore = "reads the voxcpm2 release; runs on the Apple GPU"]
fn voxcpm2_a_rows_patch_is_its_own() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine) = engine(
        device,
        VoxRoom {
            seats: 8,
            positions: 512,
        },
    );
    let ids = station().ids();
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let short = SpeechPrompt::build(
        &ids[..ids.len() / 2],
        &Voice::None,
        shape.special,
        shape.patch_values(),
    );
    let (_, request) = request(&shape, ids.len());
    let request = VoxRequest {
        min_patches: 4,
        ..request
    };
    let alone = engine.acquire().expect("a seat");
    engine
        .prefill(device, alone, &prompt, &request)
        .expect("a prompt");
    let mut solo = Vec::new();
    for patch in 0..3 {
        let x = noise(&shape, 7, patch);
        solo.push(
            engine
                .step(
                    device,
                    &[VoxRow {
                        seat: alone,
                        noise: &x,
                    }],
                )
                .expect("a round")
                .remove(0),
        );
    }
    engine.release(alone);
    let seats: Vec<usize> = (0..5).map(|_| engine.acquire().expect("a seat")).collect();
    for (index, seat) in seats.iter().enumerate() {
        let which = if index == 2 { &prompt } else { &short };
        engine
            .prefill(device, *seat, which, &request)
            .expect("a prompt");
    }
    for (patch, expected) in solo.iter().enumerate() {
        let noises: Vec<Vec<f32>> = seats
            .iter()
            .enumerate()
            .map(|(index, _)| {
                noise(
                    &shape,
                    if index == 2 { 7 } else { 100 + index as u64 },
                    patch as u32,
                )
            })
            .collect();
        let rows: Vec<VoxRow<'_>> = seats
            .iter()
            .zip(&noises)
            .map(|(seat, x)| VoxRow {
                seat: *seat,
                noise: x,
            })
            .collect();
        let batch = engine.step(device, &rows).expect("a round");
        let beside = &batch[2];
        assert!(
            beside
                .samples
                .iter()
                .zip(&expected.samples)
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && beside
                    .latents
                    .iter()
                    .zip(&expected.latents)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "patch {patch}: the row beside four others is not the row alone"
        );
    }
}

#[test]
#[ignore = "reads the voxcpm2 release; runs on the Apple GPU"]
fn voxcpm2_round_time() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine) = engine(
        device,
        VoxRoom {
            seats: 16,
            positions: 256,
        },
    );
    let ids = station().ids();
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let (_, request) = request(&shape, ids.len());
    let request = VoxRequest {
        min_patches: 64,
        max_patches: 64,
        ..request
    };
    for streams in [1_usize, 4, 8, 16] {
        let seats: Vec<usize> = (0..streams)
            .map(|_| engine.acquire().expect("a seat"))
            .collect();
        let started = Instant::now();
        for seat in &seats {
            engine
                .prefill(device, *seat, &prompt, &request)
                .expect("a prompt");
        }
        let prompt_time = started.elapsed().as_secs_f64();
        let mut times = Vec::new();
        for patch in 0..12_u32 {
            let noises: Vec<Vec<f32>> = seats
                .iter()
                .map(|seat| noise(&shape, *seat as u64, patch))
                .collect();
            let rows: Vec<VoxRow<'_>> = seats
                .iter()
                .zip(&noises)
                .map(|(seat, x)| VoxRow {
                    seat: *seat,
                    noise: x,
                })
                .collect();
            let started = Instant::now();
            engine.step(device, &rows).expect("a round");
            times.push(started.elapsed().as_secs_f64());
        }
        let mean = times[2..].iter().sum::<f64>() / (times.len() - 2) as f64;
        eprintln!(
            "{streams} streams: prompts {:.1} ms, a round {:.1} ms (diagnostic), {:.2} s of audio a second, real-time factor {:.3} a stream",
            prompt_time * 1e3,
            mean * 1e3,
            streams as f64 * 0.16 / mean,
            mean / 0.16
        );
        for seat in seats {
            engine.release(seat);
        }
    }
}

#[test]
#[ignore = "reads the voxcpm2 release and upstream's dump; runs on the Apple GPU"]
fn voxcpm2_encodes_a_reference_as_the_oracle() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine) = engine(
        device,
        VoxRoom {
            seats: 1,
            positions: 64,
        },
    );
    let oracle = Oracle::load(release()).expect("the oracle");
    // a recording: upstream's patches of the station sentence decoded, every third sample of 48 kHz (16 kHz)
    let case = station();
    let mut vae = oracle.new_decoder_state();
    let mut samples = Vec::new();
    for patch in 0.. {
        let latents = case.floats(&format!("p{patch:04}.patch"));
        if latents.is_empty() {
            break;
        }
        let latents = frame_major(&latents, shape.patch_frames);
        samples.extend(
            oracle
                .decode_patch(&latents, &mut vae)
                .into_iter()
                .step_by(3),
        );
    }
    let unit = shape.reference_patch_samples();
    samples.truncate(samples.len() / unit * unit);
    let expected = oracle.encode_reference(&samples, false);
    let started = Instant::now();
    let latents = engine
        .encode_reference(device, &samples)
        .expect("the reference's latents");
    let elapsed = started.elapsed().as_secs_f64();
    let again = engine.encode_reference(device, &samples).expect("again");
    let latent_error = error(&latents, &expected);
    eprintln!(
        "{} samples ({:.2} s) to {} latent frames in {:.1} ms; against the oracle {latent_error:.2e}",
        samples.len(),
        samples.len() as f64 / 16_000.0,
        latents.len() / shape.latent_width,
        elapsed * 1e3
    );
    assert_eq!(latents.len(), expected.len());
    assert!(latent_error < 1e-3, "the encoder's latents");
    assert!(
        latents
            .iter()
            .zip(&again)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "a function of the samples"
    );
}
