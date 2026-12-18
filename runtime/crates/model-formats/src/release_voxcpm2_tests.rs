// =============================================================================
// File: release_voxcpm2_tests.rs
// Description: The VoxCPM2 door's name map: every kind of release name onto the GGUF's, the rotation's own buffers set aside, and a name that is not VoxCPM2's refused.
// Example: cargo test -p tenta-model-formats release_voxcpm2
// =============================================================================

use super::{Named, name_of};

fn tensor(name: &str) -> Option<Named> {
    Some(Named::Tensor(name.to_owned()))
}

/// **Every kind of release name maps onto the GGUF's**: a stack's layers and its last norm, the modules outside the
/// stacks with their affine sidecars, the VAE decoder's first layers, blocks, residual units, sample-rate tables and last
/// layers, and the encoder's blocks.
///
/// **Mutation caught.** A unit index off by one, the sample-rate tables named with a part, a block past the rates
/// admitted, or a stack's prefix swapped.
#[test]
fn every_kind_of_release_name_maps_onto_the_gguf_s() {
    let blocks = (6, 4);
    for (published, gguf) in [
        (
            "base_lm.layers.3.self_attn.q_proj.weight",
            "tslm.blk.3.attn_q.weight",
        ),
        (
            "residual_lm.layers.7.mlp.down_proj.scales",
            "ralm.blk.7.ffn_down.scales",
        ),
        (
            "feat_encoder.encoder.layers.0.input_layernorm.weight",
            "locenc.blk.0.attn_norm.weight",
        ),
        (
            "feat_decoder.estimator.decoder.layers.11.mlp.up_proj.biases",
            "locdit.blk.11.ffn_up.biases",
        ),
        ("base_lm.norm.weight", "tslm.output_norm.weight"),
        ("base_lm.embed_tokens.weight", "tslm.token_embd.weight"),
        ("stop_head.weight", "stop.head.weight"),
        (
            "feat_decoder.estimator.time_mlp.linear_2.bias",
            "locdit.time_mlp.1.bias",
        ),
        ("feat_encoder.special_token", "locenc.cls_token"),
        (
            "audio_vae.decoder.conv_in.layers.1.weight",
            "vae.dec.layer.1.weight",
        ),
        (
            "audio_vae.decoder.blocks.layers.0.conv_t.weight",
            "vae.dec.layer.2.block.1.weight",
        ),
        (
            "audio_vae.decoder.blocks.layers.5.res3.snake2.alpha",
            "vae.dec.layer.7.block.4.2.alpha",
        ),
        ("audio_vae.decoder.snake_out.alpha", "vae.dec.layer.8.alpha"),
        ("audio_vae.decoder.conv_out.bias", "vae.dec.layer.9.bias"),
        (
            "audio_vae.decoder.sr_cond_layers.2.scale_embed.weight",
            "vae.dec.sr_cond.4.scale_embed",
        ),
        ("audio_vae.encoder.conv_in.weight", "vae.enc.conv0.weight"),
        (
            "audio_vae.encoder.blocks.layers.3.res1.conv1.bias",
            "vae.enc.blk.3.res.0.1.bias",
        ),
        (
            "audio_vae.encoder.blocks.layers.1.conv.weight",
            "vae.enc.blk.1.sub.4.weight",
        ),
        ("audio_vae.encoder.fc_mu.bias", "vae.enc.fc_mu.bias"),
    ] {
        assert_eq!(name_of(published, blocks), tensor(gguf), "{published}");
    }
    for aside in [
        "base_lm.rope.short_factor",
        "residual_lm.rope.inv_freq",
        "audio_vae.decoder._sr_boundaries",
    ] {
        assert_eq!(name_of(aside, blocks), Some(Named::Aside), "{aside}");
    }
}

#[test]
fn a_name_that_is_not_voxcpm2_s_is_refused() {
    let blocks = (6, 4);
    for refused in [
        "model.layers.0.self_attn.q_proj.weight",
        "base_lm.layers.0.self_attn.qkv.weight",
        "audio_vae.decoder.blocks.layers.6.snake.alpha",
        "audio_vae.decoder.blocks.layers.0.res4.conv1.weight",
        "audio_vae.encoder.blocks.layers.4.conv.weight",
        "base_lm.rope.cos",
    ] {
        assert_eq!(name_of(refused, blocks), None, "{refused}");
    }
}
