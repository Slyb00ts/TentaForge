// =============================================================================
// File: voxcpm2-compare.rs
// Description: VoxCPM2's CPU oracle against one case of upstream's reference dumps (scripts/voxcpm2/reference_dump.py): the prompt's states, upstream's own patches through the decoder and the local encoder, then each free-running patch's conditioning, stop logits, every guided pass on upstream's own inputs, the patch and its samples, as relative L2 errors.
// Example: cargo run --release -p tenta-tts --example voxcpm2-compare -- <model.gguf> <case.json> [patches] [reference.wav]
// =============================================================================

use std::path::Path;

use tenta_tts::voxcpm2::flow;
use tenta_tts::voxcpm2::layout::{SpeechPrompt, Voice};
use tenta_voxcpm2::oracle::{FlowRequest, Oracle};
use tenta_voxcpm2::reference::{ReferenceCase, error, frame_major};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, case, rest @ ..] = args.as_slice() else {
        return Err("usage: <model.gguf> <case.json> [patches] [reference.wav]".into());
    };
    let limit: usize = rest.first().map_or(Ok(4), |s| s.parse())?;
    let oracle = Oracle::load(Path::new(model)).map_err(|e| e.to_string())?;
    let case = ReferenceCase::read(Path::new(case)).map_err(|e| e.to_string())?;
    let ids = case.ids();
    let shape = &oracle.shape;
    let frames = shape.patch_frames;
    let voice = match rest.get(1) {
        Some(path) => {
            let samples =
                tenta_voxcpm2::reference_16k(&std::fs::read(path)?).map_err(|e| e.to_string())?;
            let latents = oracle.encode_reference(&samples, false);
            let patches = latents.len() / shape.patch_values();
            println!(
                "reference: {patches} patches, locenc_lm {:.2e}",
                error(
                    &oracle.embed_patches(&latents, patches),
                    &case.floats("prompt.locenc_lm")
                )
            );
            Voice::Reference(latents)
        }
        None => Voice::None,
    };
    let prompt = SpeechPrompt::build(&ids, &voice, shape.special, shape.patch_values());
    let request = FlowRequest {
        seed: case.seed,
        cfg: flow::DEFAULT_CFG,
        steps: flow::DEFAULT_STEPS,
        min_patches: flow::DEFAULT_MIN_PATCHES,
        max_patches: flow::max_patches(ids.len(), 2000),
    };
    println!("seed {} tokens {}", case.seed, ids.len());
    let mut seat = oracle
        .prefill(&prompt, &request)
        .map_err(|e| e.to_string())?;
    println!(
        "prompt lm_hidden {:.2e} res_hidden {:.2e}",
        error(seat.lm_hidden(), &case.floats("prompt.lm_hidden")),
        error(seat.residual_hidden(), &case.floats("prompt.res_hidden"))
    );
    let mut vae = oracle.new_decoder_state();
    let (mut worst_pcm, mut worst_enc, mut count) = (0f64, 0f64, 0);
    loop {
        let p = format!("p{count:04}");
        let latents = case.floats(&format!("{p}.patch"));
        if latents.is_empty() {
            break;
        }
        let latents = frame_major(&latents, frames);
        let pcm = oracle.decode_patch(&latents, &mut vae);
        worst_pcm = worst_pcm.max(error(&pcm, &case.floats(&format!("{p}.pcm"))));
        let enc = case.floats(&format!("{p}.locenc_lm"));
        if !enc.is_empty() {
            worst_enc = worst_enc.max(error(&oracle.embed_patches(&latents, 1), &enc));
        }
        count += 1;
    }
    println!(
        "upstream's {count} patches teacher-forced: worst pcm {worst_pcm:.2e}, worst locenc_lm {worst_enc:.2e}"
    );
    for patch in 0..limit {
        let p = format!("p{patch:04}");
        let mu = case.floats(&format!("{p}.mu"));
        if mu.is_empty() {
            break;
        }
        let cond = frame_major(&case.floats(&format!("{p}.cond")), frames);
        let mut passes = String::new();
        for j in 0.. {
            let x = case.floats(&format!("{p}.dit{j}.x"));
            if x.is_empty() {
                break;
            }
            let t = case.floats(&format!("{p}.dit{j}.t"));
            let v = case.floats(&format!("{p}.dit{j}.v"));
            let half = x.len() / 2;
            let (c, u) = oracle.velocities(&mu, &cond, &x[..half], t[0]);
            passes += &format!(
                " {:.1e}/{:.1e}",
                error(&c, &v[..half]),
                error(&u, &v[half..])
            );
        }
        let out = oracle.step(&mut seat).ok_or("no patch")?;
        println!(
            "{p} mu {:.2e} stop {:?} vs {:?} patch {:.2e} pcm {:.2e} passes(c/u){passes}",
            error(&out.mu, &mu),
            out.stop_logits,
            case.floats(&format!("{p}.stop_logit")),
            error(
                &out.latents,
                &frame_major(&case.floats(&format!("{p}.patch")), frames)
            ),
            error(&out.samples, &case.floats(&format!("{p}.pcm"))),
        );
        if out.stop {
            println!("stopped after {} patches (upstream {count})", patch + 1);
            break;
        }
    }
    Ok(())
}
