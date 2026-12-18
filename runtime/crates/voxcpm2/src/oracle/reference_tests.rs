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

/// **What the oracle over a release must hold against upstream's `f32` run**: each figure an [`error`] bound, and the
/// request's patches within `patches` of upstream's.
struct Bounds {
    prompt: f64,
    decoded: f64,
    encoded: f64,
    passes: f64,
    mu: f64,
    patch: f64,
    patches: usize,
}

/// **The oracle over the `Q8_0` release follows upstream's `f32` run within the release's rounding** (measured on
/// 2026-12-17: prompt 7.6e-3 and 5.1e-3, upstream's patches decoded 5.0e-6 and encoded 6.7e-3, patch 0's passes at
/// most 1.4e-2, its patch 9.6e-3, 31 patches as upstream's). The one-value-a-block shift of a `Q8_0` row (a zip led by
/// the output) put every figure past 1 and stopped the request after 5 patches.
#[test]
#[ignore = "reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn oracle_follows_upstream_on_the_station_sentence() {
    follows_upstream(
        Path::new(tenta_test_models::cached("voxcpm2/voxcpm2-q8_0.gguf")),
        &Bounds {
            prompt: 2e-2,
            decoded: 1e-4,
            encoded: 2e-2,
            passes: 3e-2,
            mu: 2e-2,
            patch: 3e-2,
            patches: 2,
        },
    );
}

/// **The oracle over the `Q4_K` release follows upstream's `f32` run within the release's rounding** (ADR-0071
/// amendment of 2026-12-18): measured on the GB10 at prompt 9.6e-2, encoded 1.0e-1, the guided passes up to 0.40,
/// mu 5.8e-2, the first patch 0.14 and 36 patches against upstream's 31; the bounds are about 1.5 times those
/// figures and six patches (`evidence/TF-P02-082/gb10-voxcpm2-q4k-20261218.md`).
#[test]
#[ignore = "reads the voxcpm2 Q4_K release and upstream's dump from the test models' directory"]
fn oracle_follows_upstream_on_the_station_sentence_over_the_q4k_release() {
    follows_upstream(
        Path::new(tenta_test_models::cached("voxcpm2/voxcpm2-q4_k.gguf")),
        &Bounds {
            prompt: 1.5e-1,
            decoded: 1e-4,
            encoded: 1.5e-1,
            passes: 6e-1,
            mu: 1e-1,
            patch: 2e-1,
            patches: 6,
        },
    );
}

/// **The oracle over the MLX int4 release follows upstream's `f32` run within the release's rounding**
/// (ADR-0071 amendment of 2026-12-18): its weights are the release's affine codes dequantised by MLX's definition, so
/// every figure is the release's own loss (our served road's error against this oracle is measured apart). Measured on
/// 2026-12-18 at prompt 1.24e-1 and 7.95e-2, upstream's patches decoded 5.3e-6 and encoded 1.57e-1, patch 0's passes
/// at most 2.30e-1, mu 9.8e-2, its patch 2.30e-1 and 27 patches against upstream's 31, the order of the `Q4_K` release's;
/// the bounds are about 1.5 times those figures and six patches
/// (`evidence/TF-P02-082/apple-voxcpm2-mlx-int4-20261218.md`).
#[test]
#[ignore = "reads the voxcpm2 MLX int4 release and upstream's dump from the test models' directory"]
fn oracle_follows_upstream_on_the_station_sentence_over_the_mlx_int4_release() {
    follows_upstream(
        Path::new(tenta_test_models::path("voxcpm2/mlx-int4")),
        &Bounds {
            prompt: 2e-1,
            decoded: 1e-4,
            encoded: 2.5e-1,
            passes: 3.5e-1,
            mu: 1.5e-1,
            patch: 3.5e-1,
            patches: 6,
        },
    );
}

fn follows_upstream(path: &Path, bounds: &Bounds) {
    let release = path.display();
    let oracle = Oracle::load(path).expect("the release");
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
    let lm = error(seat.lm_hidden(), &case.floats("prompt.lm_hidden"));
    let residual = error(seat.residual_hidden(), &case.floats("prompt.res_hidden"));
    eprintln!("{release}: prompt {lm:.2e} and {residual:.2e}");
    assert!(lm < bounds.prompt && residual < bounds.prompt);

    let mut vae = oracle.new_decoder_state();
    let mut upstream_patches: usize = 0;
    let (mut most_decoded, mut most_encoded) = (0f64, 0f64);
    loop {
        let p = format!("p{upstream_patches:04}");
        let latents = case.floats(&format!("{p}.patch"));
        if latents.is_empty() {
            break;
        }
        let latents = frame_major(&latents, frames);
        let pcm = oracle.decode_patch(&latents, &mut vae);
        let decoded = error(&pcm, &case.floats(&format!("{p}.pcm")));
        assert!(decoded < bounds.decoded, "{p} decoded {decoded:.2e}");
        let encoded = oracle.embed_patches(&latents, 1);
        let encoded = error(&encoded, &case.floats(&format!("{p}.locenc_lm")));
        assert!(encoded < bounds.encoded, "{p} encoded {encoded:.2e}");
        most_decoded = most_decoded.max(decoded);
        most_encoded = most_encoded.max(encoded);
        upstream_patches += 1;
    }
    eprintln!(
        "{release}: upstream's patches decoded {most_decoded:.2e}, encoded {most_encoded:.2e}"
    );
    assert_eq!(upstream_patches, 31);

    let mu = case.floats("p0000.mu");
    let cond = frame_major(&case.floats("p0000.cond"), frames);
    let mut most_pass = 0f64;
    for j in 0..9 {
        let x = case.floats(&format!("p0000.dit{j}.x"));
        let v = case.floats(&format!("p0000.dit{j}.v"));
        let half = x.len() / 2;
        let t = case.floats(&format!("p0000.dit{j}.t"));
        let (c, u) = oracle.velocities(&mu, &cond, &x[..half], t[0]);
        let pass = error(&c, &v[..half]).max(error(&u, &v[half..]));
        eprintln!("{release}: pass {j} {pass:.2e}");
        assert!(pass < bounds.passes, "pass {j} {pass:.2e}");
        most_pass = most_pass.max(pass);
    }
    let first = oracle.step(&mut seat).expect("a patch");
    let mu_error = error(&first.mu, &mu);
    let patch_error = error(
        &first.latents,
        &frame_major(&case.floats("p0000.patch"), frames),
    );
    eprintln!("{release}: passes {most_pass:.2e}, mu {mu_error:.2e}, patch {patch_error:.2e}");
    assert!(mu_error < bounds.mu);
    assert!(patch_error < bounds.patch);
    let mut patches: usize = 1;
    while let Some(patch) = oracle.step(&mut seat) {
        patches += 1;
        if patch.stop {
            break;
        }
    }
    eprintln!("{release}: {patches} patches, upstream {upstream_patches}");
    assert!(
        patches.abs_diff(upstream_patches) <= bounds.patches,
        "{patches} patches"
    );
}
