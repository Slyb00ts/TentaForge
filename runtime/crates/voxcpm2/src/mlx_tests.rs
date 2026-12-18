// =============================================================================
// File: mlx_tests.rs
// Description: The MLX release's convolution layouts held on the host, and the release read through the door held to the GGUF's shape, names, rotation factors and folded VAE weights.
// Example: cargo test -p tenta-voxcpm2 mlx
// =============================================================================

use std::path::Path;

use super::{channels_last_to_torch, transposed_channels_last_to_torch};
use crate::shape::VoxShape;
use crate::weights::GgufTensors;

#[test]
fn a_channels_last_convolution_is_turned_into_pytorch_s_layouts() {
    let (outputs, kernel, inputs) = (2, 3, 4);
    // the release's value at (o, k, i) is o·100 + k·10 + i
    let release: Vec<f32> = (0..outputs)
        .flat_map(|o| {
            (0..kernel).flat_map(move |k| (0..inputs).map(move |i| (o * 100 + k * 10 + i) as f32))
        })
        .collect();
    let conv = channels_last_to_torch(&release, (outputs, kernel, inputs)).expect("a conv");
    let up =
        transposed_channels_last_to_torch(&release, (outputs, kernel, inputs)).expect("a conv");
    for o in 0..outputs {
        for k in 0..kernel {
            for i in 0..inputs {
                let value = (o * 100 + k * 10 + i) as f32;
                assert_eq!(conv[(o * inputs + i) * kernel + k], value);
                assert_eq!(up[(i * outputs + o) * kernel + k], value);
            }
        }
    }
    assert!(channels_last_to_torch(&release, (outputs, kernel, inputs + 1)).is_err());
    // a depthwise and a 1×1 convolution's layouts are the same values in the same order
    let depthwise: Vec<f32> = (0..14).map(|v| v as f32).collect();
    assert_eq!(
        channels_last_to_torch(&depthwise, (2, 7, 1)).expect("depthwise"),
        depthwise
    );
    assert_eq!(
        channels_last_to_torch(&depthwise, (2, 1, 7)).expect("1x1"),
        depthwise
    );
}

/// **The MLX release is the GGUF's model**: read through the release door, its keys answer the GGUF's shape word for
/// word, the rotation's factors bit for bit (the block a load carries is the same from either file), every tensor of
/// the release is a tensor of the GGUF (a folded convolution's weight one of its `weight_v`, MLX's sidecars ones of
/// their codes'), every tensor the loader reads from the GGUF is one of the release, and every VAE convolution of the
/// release, turned into PyTorch's layout, is the GGUF's weight norm folded, to `f32` rounding.
#[test]
#[ignore = "reads the voxcpm2 GGUF and its MLX int4 release from the test models' directories"]
fn the_mlx_release_is_the_gguf_s_model() {
    let mut release = GgufTensors::open(Path::new(&tenta_test_models::path("voxcpm2/mlx-int4")))
        .expect("the MLX release");
    let mut gguf = GgufTensors::open(Path::new(tenta_test_models::cached(
        "voxcpm2/voxcpm2-q8_0.gguf",
    )))
    .expect("the GGUF");
    let shape = VoxShape::of_tensors(&mut release).expect("the release's shape");
    let theirs = VoxShape::of_tensors(&mut gguf).expect("the GGUF's shape");
    assert_eq!(shape, theirs);
    let bits = |factors: &[f32]| factors.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&shape.rope_short_factors),
        bits(&theirs.rope_short_factors)
    );
    assert_eq!(
        shape.metadata_block().expect("a block"),
        theirs.metadata_block().expect("a block")
    );
    let mut mapped = std::collections::BTreeSet::new();
    for name in release.names() {
        let codes = name
            .strip_suffix(".scales")
            .or_else(|| name.strip_suffix(".biases"))
            .map_or_else(|| name.clone(), |stem| format!("{stem}.weight"));
        let folded = codes
            .strip_suffix(".weight")
            .map(|stem| format!("{stem}.weight_v"));
        let held = if gguf.holds(&codes) {
            codes
        } else {
            folded
                .filter(|name| gguf.holds(name))
                .unwrap_or_else(|| panic!("`{name}`, which the GGUF holds not"))
        };
        mapped.insert(held);
    }
    let unread_by_the_loader = |name: &str| {
        name == "tokenizer.vocab_tensor"
            || name == "vae.decoder_sr_bin_boundaries"
            || name.starts_with("tslm.rope_long")
            || name.starts_with("vae.enc.fc_logvar.")
            || name.ends_with(".weight_g")
    };
    for name in gguf.names() {
        assert!(
            unread_by_the_loader(&name) || mapped.contains(&name),
            "the GGUF's `{name}` has no tensor of the release"
        );
    }
    // the VAE's convolutions: the release's folded and channels-last weights against the GGUF's norms folded
    let mut convolutions = 0;
    for name in release.names() {
        let Some(stem) = name.strip_suffix(".weight") else {
            continue;
        };
        if !name.starts_with("vae.") {
            continue;
        }
        let (_, dimensions, _) = release.raw(&name).expect("a release tensor");
        // the door writes the release's `outputs × kernel × inputs` reversed, as the GGUF writes its dimensions
        let [inputs, kernel, outputs] = dimensions[..] else {
            panic!("`{name}` is no convolution")
        };
        let dims = (outputs as usize, kernel as usize, inputs as usize);
        let values = release
            .counted(&name, dims.0 * dims.1 * dims.2)
            .expect("f32 values");
        // a decoder block's `block.1` is its transposed convolution, `inputs × outputs × kernel` in PyTorch's layout
        let transposed = stem.starts_with("vae.dec.layer.") && stem.ends_with(".block.1");
        let (torch, first, rest) = if transposed {
            (
                transposed_channels_last_to_torch(&values, dims).expect("a layout"),
                dims.2,
                dims.0 * dims.1,
            )
        } else {
            (
                channels_last_to_torch(&values, dims).expect("a layout"),
                dims.0,
                dims.1 * dims.2,
            )
        };
        let folded = gguf
            .weight_normed(stem, [first, rest, 1], false)
            .expect("the GGUF's weight norm");
        let largest = folded.iter().fold(0.0_f32, |most, v| most.max(v.abs()));
        for (at, (ours, theirs)) in torch.iter().zip(&folded).enumerate() {
            assert!(
                (ours - theirs).abs() <= largest * 4e-7,
                "`{name}` value {at}: the release's {ours} against the GGUF's folded {theirs}"
            );
        }
        convolutions += 1;
    }
    eprintln!("{convolutions} VAE convolutions agree with the GGUF's folded norms");
}
