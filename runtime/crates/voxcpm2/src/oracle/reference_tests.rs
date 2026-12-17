// =============================================================================
// File: reference_tests.rs
// Description: The CPU oracle held to upstream's own run (scripts/voxcpm2/reference_dump.py, the CPU float32 set) on the Polish station sentence: the prompt's states, the decoder and local encoder on upstream's patches, the first patch's every guided pass, and the request's length.
// Example: cargo test -p tenta-tts --release -- --ignored oracle_follows_upstream
// =============================================================================

use std::path::Path;

use super::{FlowRequest, Oracle};
use crate::reference::{ReferenceCase, error, frame_major};
use tenta_tts::voxcpm2::flow;
use tenta_tts::voxcpm2::layout::{SpeechPrompt, Voice};

/// **The oracle over the `Q8_0` release follows upstream's `f32` run within the release's rounding** (measured on
/// 2026-12-17: prompt 7.6e-3 and 5.1e-3, upstream's patches decoded 5.0e-6 and encoded 6.7e-3, patch 0's passes at
/// most 1.4e-2, its patch 9.6e-3, 31 patches as upstream's). The one-value-a-block shift of a `Q8_0` row (a zip led by
/// the output) put every figure past 1 and stopped the request after 5 patches.
#[test]
#[ignore = "reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn oracle_follows_upstream_on_the_station_sentence() {
    let oracle = Oracle::load(Path::new(tenta_test_models::cached(
        "voxcpm2/voxcpm2-q8_0.gguf",
    )))
    .expect("the release");
    let case = ReferenceCase::read(Path::new(tenta_test_models::path(
        "voxcpm2/reference/cpu-float32/text.pl03-station.s1234.json",
    )))
    .expect("the dump");
    let shape = &oracle.shape;
    let frames = shape.patch_frames;
    let ids = case.ids();
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let request = FlowRequest {
        seed: case.seed,
        cfg: flow::DEFAULT_CFG,
        steps: flow::DEFAULT_STEPS,
        min_patches: flow::DEFAULT_MIN_PATCHES,
        max_patches: flow::max_patches(ids.len(), 2000),
    };
    let mut seat = oracle.prefill(&prompt, &request).expect("a seat");
    assert!(error(seat.lm_hidden(), &case.floats("prompt.lm_hidden")) < 2e-2);
    assert!(error(seat.residual_hidden(), &case.floats("prompt.res_hidden")) < 2e-2);

    let mut vae = oracle.new_decoder_state();
    let mut upstream_patches: usize = 0;
    loop {
        let p = format!("p{upstream_patches:04}");
        let latents = case.floats(&format!("{p}.patch"));
        if latents.is_empty() {
            break;
        }
        let latents = frame_major(&latents, frames);
        let pcm = oracle.decode_patch(&latents, &mut vae);
        assert!(
            error(&pcm, &case.floats(&format!("{p}.pcm"))) < 1e-4,
            "{p} decoded"
        );
        let encoded = oracle.embed_patches(&latents, 1);
        assert!(
            error(&encoded, &case.floats(&format!("{p}.locenc_lm"))) < 2e-2,
            "{p} encoded"
        );
        upstream_patches += 1;
    }
    assert_eq!(upstream_patches, 31);

    let mu = case.floats("p0000.mu");
    let cond = frame_major(&case.floats("p0000.cond"), frames);
    for j in 0..9 {
        let x = case.floats(&format!("p0000.dit{j}.x"));
        let v = case.floats(&format!("p0000.dit{j}.v"));
        let half = x.len() / 2;
        let t = case.floats(&format!("p0000.dit{j}.t"));
        let (c, u) = oracle.velocities(&mu, &cond, &x[..half], t[0]);
        assert!(
            error(&c, &v[..half]) < 3e-2 && error(&u, &v[half..]) < 3e-2,
            "pass {j}"
        );
    }
    let first = oracle.step(&mut seat).expect("a patch");
    assert!(error(&first.mu, &mu) < 2e-2);
    assert!(
        error(
            &first.latents,
            &frame_major(&case.floats("p0000.patch"), frames)
        ) < 3e-2
    );
    let mut patches: usize = 1;
    while let Some(patch) = oracle.step(&mut seat) {
        patches += 1;
        if patch.stop {
            break;
        }
    }
    assert!(patches.abs_diff(upstream_patches) <= 2, "{patches} patches");
}
