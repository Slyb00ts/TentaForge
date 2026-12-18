// =============================================================================
// File: mlx.rs
// Description: The two channels-last convolution layouts of VoxCPM2's MLX release (ADR-0070, ADR-0071), turned back into PyTorch's by the loader.
// Example: let torch = tenta_voxcpm2::mlx::channels_last_to_torch(&values, (outputs, kernel, inputs))?;
// =============================================================================

//! **What an MLX release stores differently**, undone by the one loader. The release door
//! (`tenta_model_formats::read_release`) names every tensor of the release as the GGUF does and writes its keys, so a
//! release directory is read as a document; what is left to the loader is the release's own layouts: its weight norms
//! are already folded (a `.weight` where the GGUF holds `.weight_g` and `.weight_v`) and its convolutions are
//! channels-last (`outputs × kernel × inputs`, MLX's `conv1d`), which [`channels_last_to_torch`] and
//! [`transposed_channels_last_to_torch`] turn back into the layouts the folds read.

use tenta_tts::TtsRefusal;

fn refused(text: impl Into<String>) -> TtsRefusal {
    TtsRefusal(text.into())
}

/// **A convolution's weight in PyTorch's layout** (`outputs × inputs × kernel`, `Conv1d`'s) from the release's
/// channels-last one (`outputs × kernel × inputs`, MLX's `conv1d`): the value at `(o, k, i)` moved to `(o, i, k)`. A
/// depthwise or a 1×1 convolution's two layouts are the same values in the same order.
///
/// # Errors
///
/// Values that are not `outputs · kernel · inputs`.
pub fn channels_last_to_torch(
    values: &[f32],
    (outputs, kernel, inputs): (usize, usize, usize),
) -> Result<Vec<f32>, TtsRefusal> {
    if values.len() != outputs * kernel * inputs {
        return Err(refused(format!(
            "{} values are not a {outputs} x {kernel} x {inputs} convolution",
            values.len()
        )));
    }
    let mut torch = Vec::with_capacity(values.len());
    for o in 0..outputs {
        for i in 0..inputs {
            for k in 0..kernel {
                torch.push(
                    values
                        .get((o * kernel + k) * inputs + i)
                        .copied()
                        .unwrap_or(0.0),
                );
            }
        }
    }
    Ok(torch)
}

/// **A transposed convolution's weight in PyTorch's layout** (`inputs × outputs × kernel`, `ConvTranspose1d`'s) from
/// the release's channels-last one (`outputs × kernel × inputs`, MLX's `conv_transpose1d`): the value at `(o, k, i)`
/// moved to `(i, o, k)`.
///
/// # Errors
///
/// Values that are not `outputs · kernel · inputs`.
pub fn transposed_channels_last_to_torch(
    values: &[f32],
    (outputs, kernel, inputs): (usize, usize, usize),
) -> Result<Vec<f32>, TtsRefusal> {
    if values.len() != outputs * kernel * inputs {
        return Err(refused(format!(
            "{} values are not a {outputs} x {kernel} x {inputs} transposed convolution",
            values.len()
        )));
    }
    let mut torch = Vec::with_capacity(values.len());
    for i in 0..inputs {
        for o in 0..outputs {
            for k in 0..kernel {
                torch.push(
                    values
                        .get((o * kernel + k) * inputs + i)
                        .copied()
                        .unwrap_or(0.0),
                );
            }
        }
    }
    Ok(torch)
}

#[cfg(test)]
#[path = "mlx_tests.rs"]
mod tests;
