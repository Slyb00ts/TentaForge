// =============================================================================
// File: nemochonk_sidecars.rs
// Description: Nano CPU reference for MTP input and Pixtral output projections.
// Example: let hidden = mtp_input(&embedding, &prior, &enorm, &hnorm, &projection);
// =============================================================================

//! All matrices are widened from their original encoding, output row first.
//! This reference starts after the tower and before the MTP attention block.

fn norm(row: &[f32], gain: &[f32]) -> Vec<f64> {
    let square = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let divisor = (square / row.len() as f64 + 1e-5).sqrt();
    row.iter()
        .zip(gain)
        .map(|(&x, &g)| f64::from(x) * f64::from(g) / divisor)
        .collect()
}

fn project(matrix: &[f32], x: &[f64]) -> Vec<f64> {
    matrix
        .chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(&w, &v)| f64::from(w) * v).sum())
        .collect()
}

/// The MTP block consumes the projected concatenation in embedding-first order.
pub fn mtp_input(
    embedding: &[f32],
    prior: &[f32],
    enorm: &[f32],
    hnorm: &[f32],
    projection: &[f32],
) -> Option<Vec<f64>> {
    if [embedding, prior, enorm, hnorm]
        .iter()
        .any(|r| r.len() != 3072)
        || projection.len() != 6144 * 3072
    {
        return None;
    }
    let mut row = norm(embedding, enorm);
    row.extend(norm(prior, hnorm));
    let out = project(projection, &row);
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// A row-major grid of final tower states. Merge each 2x2 group in
/// channel-major order, then insert one learned separator between grid rows.
/// The processor is responsible for image delimiters and the original pixels.
pub fn vision_projection(
    patches: &[f32],
    columns: usize,
    gain: &[f32],
    merger: &[f32],
    up: &[f32],
    down: &[f32],
    separator: &[f32],
) -> Option<Vec<f64>> {
    if !(2..=110).contains(&columns)
        || !columns.is_multiple_of(2)
        || !patches.len().is_multiple_of(2048 * columns * 2)
        || patches.is_empty()
        || patches.len() > 110 * columns * 2048
        || gain.len() != 2048
        || merger.len() != 8192 * 2048
        || up.len() != 2048 * 3072
        || down.len() != 3072 * 3072
        || separator.len() != 3072
    {
        return None;
    }
    let mut sequence = Vec::new();
    for (i, pair) in patches.chunks_exact(2 * columns * 2048).enumerate() {
        if i != 0 {
            sequence.extend(separator.iter().copied().map(f64::from));
        }
        for left in (0..columns).step_by(2) {
            let mut merged_input = [0.; 8192];
            for (lane, offset) in [0, 1, columns, columns + 1].into_iter().enumerate() {
                let start = (left + offset) * 2048;
                let normalized = norm(&pair[start..start + 2048], gain);
                for (channels, value) in merged_input
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(normalized)
                {
                    channels[lane] = value;
                }
            }
            let mut hidden = project(up, &project(merger, &merged_input));
            for x in &mut hidden {
                let arg = (2. / std::f64::consts::PI).sqrt() * (*x + 0.044715 * x.powi(3));
                *x *= 0.5 * (1. + arg.tanh());
            }
            sequence.extend(project(down, &hidden));
        }
    }
    sequence.iter().all(|x| x.is_finite()).then_some(sequence)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::ReferenceQuantization;

    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(std::path::Path::new(tenta_test_models::path("sidecars")).join(name)).unwrap()
    }

    fn weight(name: &str, elements: usize) -> Vec<f32> {
        use sha2::{Digest, Sha256};
        let raw = fixture(name);
        let digest: [u8; 32] = Sha256::digest(&raw).into();
        let manifest = String::from_utf8(fixture("sidecars.tsv")).unwrap();
        let fields = manifest
            .lines()
            .map(|line| line.split('\t').collect::<Vec<_>>())
            .find(|r| r[1] == name)
            .unwrap();
        assert_eq!(digest.map(|b| format!("{b:02x}")).concat(), fields[5]);
        let layout = match fields[2] {
            "0" => ReferenceQuantization::F32,
            "8" => ReferenceQuantization::Q8_0,
            _ => panic!("unexpected fixture format"),
        };
        let mut out = vec![0.; elements];
        layout.decode_row(&raw, &mut out).unwrap();
        out
    }

    fn compare(file: &str, input_len: usize, run: impl FnOnce(&[f32]) -> Vec<f64>) {
        let data = fixture(file);
        let (input, expected) = data.split_at(input_len * 4);
        let input: Vec<_> = input
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let output = run(&input);
        assert_eq!(output.len() * 8, expected.len());
        let mut max_error = 0f64;
        for (i, (&x, &word)) in output.iter().zip(expected.as_chunks::<8>().0).enumerate() {
            let error = (x - f64::from_le_bytes(word)).abs();
            assert!(error < 1e-9, "{file} at {i} error {error}");
            max_error = max_error.max(error);
        }
        eprintln!("{file} {} values, max error {max_error}", output.len());
    }

    #[test]
    #[ignore = "reads the sampled MTP weights"]
    fn embedding_precedes_hidden_in_mtp() {
        let e = weight("blk.40.nextn.enorm.weight", 3072);
        let h = weight("blk.40.nextn.hnorm.weight", 3072);
        let projection = weight("blk.40.nextn.eh_proj.weight", 6144 * 3072);
        compare("mtp.bin", 6144, |x| {
            mtp_input(&x[..3072], &x[3072..], &e, &h, &projection).unwrap()
        });
    }

    #[test]
    #[ignore = "reads the sampled Pixtral weights"]
    fn rectangular_image_merges_channels_before_spatial_offsets() {
        let norm = weight("mm.input_norm.weight", 2048);
        let merger = weight("mm.patch_merger.weight", 8192 * 2048);
        let up = weight("mm.1.weight", 2048 * 3072);
        let down = weight("mm.2.weight", 3072 * 3072);
        let br = weight("v.token_embd.img_break", 3072);
        compare("vision.bin", 24 * 2048, |x| {
            let render = |width| vision_projection(x, width, &norm, &merger, &up, &down, &br);
            for bad in [0, 3, 8, usize::MAX] {
                assert!(render(bad).is_none());
            }
            let result = render(6).unwrap();
            assert_eq!(result.len(), 7 * 3072);
            assert!(
                result[3 * 3072..4 * 3072]
                    .iter()
                    .copied()
                    .eq(br.iter().copied().map(f64::from))
            );
            result
        });
    }
}
