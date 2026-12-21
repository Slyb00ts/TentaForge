// =============================================================================
// File: nemochonk.rs
// Description: Independent f64 reference operations for NemoChonk Nano Preview.
// Example: let output = delta_step(&mut state, &q, &keys, &values, log_decay, beta);
// =============================================================================

//! The GDP core takes the normalized query and keys after convolution. The
//! projection, convolution, output gating and normalization are separate.
//! One head carries one row per value channel and one column per key channel.
//! The three corrections for a token depend on each other in order. Decay
//! applies once before them, and only the final state is queried.

#[path = "nemochonk_sidecars.rs"]
pub mod sidecars;

/// Advance one GDP head by one token. The supplied betas are post-sigmoid.
/// State is indexed by value channel, then key channel.
pub fn delta_step(
    state: &mut [[f64; 128]; 64],
    query: &[f64; 128],
    keys: &[[f64; 128]; 3],
    values: &[[f64; 64]; 3],
    log_decay: f64,
    beta: [f64; 3],
) -> [f64; 64] {
    let decay = log_decay.exp();
    let mut output = [0.0; 64];
    for (channel, row) in state.iter_mut().enumerate() {
        for x in row.iter_mut() {
            *x *= decay;
        }
        let dot = |a: &[f64; 128], b: &[f64; 128]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        for ((key, value), rate) in keys.iter().zip(values).zip(beta) {
            let error = value[channel] - dot(row, key);
            let correction = rate * error;
            for (x, k) in row.iter_mut().zip(key) {
                *x += correction * k;
            }
        }
        output[channel] = dot(row, query) / 128f64.sqrt();
    }
    output
}

/// Score one normalized index key from the four projected queries and the
/// unscaled, signed head weights. The target's cache conversion precedes this.
pub fn index_score(query: &[[f64; 128]; 4], key: &[f64; 128], weights: [f64; 4]) -> Option<f64> {
    let mut score = 0.;
    for (q, weight) in query.iter().zip(weights) {
        let dot = q.iter().zip(key).map(|(x, y)| x * y).sum::<f64>();
        if !dot.is_finite() {
            return None;
        }
        score += dot.max(0.) * (weight / 512f64.sqrt());
    }
    score.is_finite().then_some(score)
}

/// Select visible positions for one causal sequence, in chronological order.
/// Slices concatenate in sequence order and may be empty. Every visible score
/// must be finite. Equal scores prefer the earlier global position, including
/// across slice boundaries. The external CPU top-k has no portable tie rule.
pub fn sparse_positions(slices: &[&[f64]], visible: usize) -> Option<Vec<usize>> {
    const LIMIT: usize = 2048;
    fn retain(rows: &mut Vec<(usize, f64)>) {
        if rows.len() > LIMIT {
            rows.select_nth_unstable_by(LIMIT, |(i, a), (j, b)| {
                b.partial_cmp(a).expect("finite scores").then(i.cmp(j))
            });
            rows.truncate(LIMIT);
        }
    }

    let mut merged = Vec::new();
    let mut local = Vec::new();
    let mut start = 0;
    for slice in slices {
        let count = slice.len().min(visible - start);
        for (i, &score) in slice[..count].iter().enumerate() {
            if !score.is_finite() {
                return None;
            }
            local.push((start + i, score));
            if local.len() == 2 * LIMIT {
                retain(&mut local);
            }
        }
        retain(&mut local);
        merged.append(&mut local);
        retain(&mut merged);
        start += count;
        if start == visible {
            break;
        }
    }
    if start != visible {
        return None;
    }
    let mut positions = merged.into_iter().map(|(i, _)| i).collect::<Vec<_>>();
    positions.sort_unstable();
    Some(positions)
}

/// One contiguous interval of the single shared KV head, in logical order.
/// Scores are the signed indexer outputs, independent of the attention logits.
#[cfg(test)]
struct SparseSlice<'a> {
    scores: &'a [f64],
    keys: &'a [[f64; 256]],
    values: &'a [[f64; 256]],
}

/// Return one attention head after global selection. Walk each interval in
/// order so a change of rank count cannot change reference reduction order.
/// The caller provides one disjoint interval per rank, including empty ones.
#[cfg(test)]
fn indexed_attention(
    query: &[f64; 256],
    slices: &[SparseSlice<'_>],
    visible: usize,
) -> Option<[f64; 256]> {
    if visible == 0
        || slices
            .iter()
            .any(|s| s.scores.len() != s.keys.len() || s.keys.len() != s.values.len())
    {
        return None;
    }
    let scores = slices.iter().map(|s| s.scores).collect::<Vec<_>>();
    let positions = sparse_positions(&scores, visible)?;
    let mut selected = Vec::with_capacity(positions.len());
    let mut start = 0usize;
    let mut remaining = positions.as_slice();
    let mut maximum = f64::NEG_INFINITY;
    for s in slices {
        let end = start.checked_add(s.keys.len())?;
        while let Some(&i) = remaining.first() {
            if i >= end {
                break;
            }
            let key = &s.keys[i - start];
            let logit = query.iter().zip(key).map(|(x, y)| x * y).sum::<f64>() / 16.;
            if !logit.is_finite() {
                return None;
            }
            maximum = maximum.max(logit);
            selected.push((logit, &s.values[i - start]));
            remaining = &remaining[1..];
        }
        if remaining.is_empty() {
            break;
        }
        start = end;
    }
    let mut output = [0.; 256];
    let mut denom = 0.;
    for (logit, value) in selected {
        let p = (logit - maximum).exp();
        denom += p;
        for (sum, v) in output.iter_mut().zip(value) {
            *sum += p * v;
        }
    }
    for x in &mut output {
        *x /= denom;
    }
    output.iter().all(|v| v.is_finite()).then_some(output)
}

/// Decode one little-endian row from a Nano target by its GGUF tensor type.
/// File labels do not determine the row encoding. Callers must discard the
/// output on error. The registry defines the K and IQ codebooks.
pub fn decode_weight_row(
    registry: &tenta_quant::NumericRegistry,
    code: u32,
    bytes: &[u8],
    out: &mut [f32],
) -> Result<(), String> {
    use crate::gguf::ReferenceQuantization as Layout;
    use tenta_quant::{
        BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, RegisteredSemanticRef,
        ScalarByteOrder, decode_block, standard_alias,
    };
    if out.is_empty() {
        return Err("empty Nano row".into());
    }
    let layout = match code {
        0 => Some(Layout::F32),
        8 => Some(Layout::Q8_0),
        30 => Some(Layout::Bf16),
        39 => Some(Layout::Mxfp4),
        _ => None,
    };
    if let Some(layout) = layout {
        return layout.decode_row(bytes, out).map_err(|e| e.to_string());
    }
    let name = match code {
        12 => "gguf-q4-k",
        13 => "gguf-q5-k",
        14 => "gguf-q6-k",
        16 => "gguf-iq2-xxs",
        17 => "gguf-iq2-xs",
        18 => "gguf-iq3-xxs",
        19 => "gguf-iq1-s",
        21 => "gguf-iq3-s",
        22 => "gguf-iq2-s",
        23 => "gguf-iq4-xs",
        _ => return Err(format!("unsupported Nano GGUF row type {code}")),
    };
    let failed = |e: tenta_quant::NumericError| e.to_string();
    let alias = standard_alias(registry, name).map_err(failed)?;
    let storage =
        RegisteredSemanticRef::of(registry.resolve(&alias).map_err(failed)?).map_err(failed)?;
    let format = registry
        .require_standard_block_storage(&storage, name)
        .map_err(failed)?;
    let stride = usize::try_from(format.block_bytes()).map_err(|e| e.to_string())?;
    let count = out.len() / K_QUANT_ELEMENTS;
    if format.block_elements() != K_QUANT_ELEMENTS as u64
        || !out.len().is_multiple_of(K_QUANT_ELEMENTS)
        || count.checked_mul(stride) != Some(bytes.len())
    {
        return Err(format!("invalid {name} row length"));
    }
    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks: count as u64,
        input_bytes: bytes.len() as u64,
        output_elements: out.len() as u64,
    });
    let mut bits = [0; K_QUANT_ELEMENTS];
    for (block, values) in bytes
        .chunks_exact(stride)
        .zip(out.as_chunks_mut::<K_QUANT_ELEMENTS>().0)
    {
        decode_block(
            registry,
            &storage,
            BlockInput {
                bytes: block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut bits,
            &mut budget,
        )
        .map_err(failed)?;
        *values = bits.map(f32::from_bits);
    }
    Ok(())
}

/// Project five block readouts, ordered by target layer, into one normalized
/// context row. The caller supplies the widened BF16 matrix and gain from the
/// authenticated draft. This operation does not obtain the readouts itself.
pub fn draft_context(
    readouts: [(usize, &[f32]); 5],
    matrix: &[f32],
    gain: &[f32],
) -> Option<Vec<f64>> {
    const WIDTH: usize = 3072;
    const INPUT: usize = WIDTH * 5;
    if matrix.len() != WIDTH * INPUT
        || gain.len() != WIDTH
        || readouts
            .iter()
            .zip([0, 10, 19, 29, 39])
            .any(|(&(id, row), wanted)| id != wanted || row.len() != WIDTH)
    {
        return None;
    }
    let input: Vec<f64> = readouts
        .into_iter()
        .flat_map(|(_, row)| row.iter().copied().map(f64::from))
        .collect();
    let mut result: Vec<f64> = matrix
        .as_chunks::<INPUT>()
        .0
        .iter()
        .map(|row| {
            row.iter()
                .zip(&input)
                .map(|(&w, &x)| f64::from(w) * x)
                .sum()
        })
        .collect();
    let denom = (result.iter().map(|x| x * x).sum::<f64>() / WIDTH as f64 + 1e-6).sqrt();
    if !denom.is_finite() {
        return None;
    }
    for (x, &scale) in result.iter_mut().zip(gain) {
        *x = *x / denom * f64::from(scale);
        if !x.is_finite() {
            return None;
        }
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_heads_rectify_before_signed_weighting() {
        let mut q = [[0.; 128]; 4];
        for (i, head) in q.iter_mut().enumerate() {
            head[i] = 1.;
        }
        let mut k = [0.; 128];
        k[..4].copy_from_slice(&[-3., 2., 4., 1.]);
        let weights = [1., -5., 1., 2.];
        assert!((index_score(&q, &k, weights).unwrap() + 4. / 512f64.sqrt()).abs() < 1e-14);
        k[0] = f64::NAN;
        assert_eq!(index_score(&q, &k, weights), None);
    }

    #[test]
    fn causal_selection_matches_full_sort_at_uneven_cuts_and_ties() {
        let mut scores: Vec<_> = (0..10009).map(|i| f64::from((i * 331) % 491)).collect();
        scores[10008] = f64::NAN;
        for visible in [0, 1, 2047, 2048, 2049, 8195, 10008] {
            let mut expected = (0..visible).collect::<Vec<_>>();
            expected.sort_by(|&i, &j| scores[j].partial_cmp(&scores[i]).unwrap());
            expected.truncate(2048);
            expected.sort_unstable();
            for ranks in [1, 2, 3, 4, 8] {
                let slices = (0..ranks)
                    .map(|i| &scores[i * scores.len() / ranks..(i + 1) * scores.len() / ranks])
                    .collect::<Vec<_>>();
                assert_eq!(sparse_positions(&slices, visible).unwrap(), expected);
            }
        }
        assert_eq!(sparse_positions(&[&scores], scores.len()), None);
        assert_eq!(sparse_positions(&[&scores[..2]], 3), None);
        let zeros = [0.; 2048];
        let winners = [1.; 2048];
        let slices: &[&[f64]] = &[&zeros, &[], &winners, &[-0.]];
        assert_eq!(
            sparse_positions(slices, 4097).unwrap(),
            (2048..4096).collect::<Vec<_>>()
        );
        assert_eq!(
            sparse_positions(&[&[-0.], &zeros], 2049).unwrap(),
            (0..2048).collect::<Vec<_>>()
        );
    }

    #[test]
    fn sparse_attention_uses_global_scores_then_chronological_kv() {
        let mut keys = vec![[0.; 256]; 4099];
        let mut values = keys.clone();
        let mut scores = vec![0.; 4099];
        for i in 0..4098 {
            scores[i] = if i % 2 == 0 { 1. } else { -1. };
            keys[i][0] = 16000. + 16. * (i % 4) as f64;
            values[i].fill(if i % 4 == 0 { 2. } else { 5. });
        }
        // The last even row ties at the cutoff. The following odd row loses
        // by score. The final row is outside the visible prefix.
        values[4096][0] = f64::NAN;
        keys[4097][0] = f64::NAN;
        scores[4098] = f64::NAN;
        let mut q = [0.; 256];
        q[0] = 1.;
        let expected = (2. + 5. * 2f64.exp()) / (1. + 2f64.exp());
        let slice = |a: usize, b: usize| SparseSlice {
            scores: &scores[a..b],
            keys: &keys[a..b],
            values: &values[a..b],
        };
        let full = indexed_attention(&q, &[slice(0, 4099)], 4098).unwrap();
        assert!(full.iter().all(|x| (x - expected).abs() < 1e-12));
        for n in [1, 2, 3, 4, 8] {
            let parts = (0..n)
                .map(|i| slice(i * 4099 / n, (i + 1) * 4099 / n))
                .collect::<Vec<_>>();
            assert_eq!(indexed_attention(&q, &parts, 4098), Some(full));
        }
        assert_eq!(
            indexed_attention(&q, &[slice(0, 0), slice(0, 1), slice(1, 4099)], 1),
            Some([2.; 256])
        );
        assert_eq!(indexed_attention(&q, &[slice(0, 4099)], 4099), None);
        assert_eq!(indexed_attention(&q, &[slice(0, 0)], 0), None);
        assert_eq!(
            indexed_attention(
                &q,
                &[SparseSlice {
                    scores: &scores[..2],
                    ..slice(0, 1)
                }],
                1
            ),
            None
        );
    }

    #[test]
    fn decay_once_then_three_dependent_updates_and_one_read() {
        let mut state = [[0.; 128]; 64];
        state[63][127] = 8.;
        state[0][0] = 6.;
        let mut q = [0.; 128];
        q[127] = 1.;
        let mut v = [[0.; 64]; 3];
        v[0][63] = 2.;
        v[1][63] = 7.;
        v[2][63] = 1.;
        let y = delta_step(&mut state, &q, &[q; 3], &v, 0.5f64.ln(), [0.5; 3]);
        // 8 -> 4 -> 3 -> 5 -> 3. The orthogonal entry only decays.
        assert_eq!(state[63][127], 3.);
        assert_eq!(state[0][0], 3.);
        assert_eq!(y[63], 3. / 128f64.sqrt());
        assert_eq!(y[0], 0.);
    }

    #[test]
    #[ignore = "reads the independent CPU delta fixture"]
    fn all_heads_match_padded_cpu_operator() {
        use std::io::Read;
        let path = tenta_test_models::path("nemochonk/delta.bin");
        let mut input = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let mut scalar = || {
            let mut bytes = [0; 4];
            input.read_exact(&mut bytes).unwrap();
            f64::from(f32::from_le_bytes(bytes))
        };
        let mut max_error = 0f64;
        for _ in 0..24 {
            let mut state = std::array::from_fn(|_| std::array::from_fn(|_| scalar()));
            for _ in 0..17 {
                let q = std::array::from_fn(|_| scalar());
                let k = std::array::from_fn(|_| std::array::from_fn(|_| scalar()));
                let v = std::array::from_fn(|_| std::array::from_fn(|_| scalar()));
                let g = scalar();
                let beta = std::array::from_fn(|_| scalar());
                for y in delta_step(&mut state, &q, &k, &v, g, beta) {
                    let error = (y - scalar()).abs();
                    assert!(error <= 1e-6);
                    max_error = max_error.max(error);
                }
            }
            for x in state.iter().flatten() {
                let error = (x - scalar()).abs();
                assert!(error <= 1e-6);
                max_error = max_error.max(error);
            }
        }
        assert_eq!(input.read(&mut [0]).unwrap(), 0);
        eprintln!("maximum absolute difference {max_error}");
    }

    #[test]
    #[ignore = "reads the independent CPU indexer fixture"]
    fn sparse_scores_and_global_membership_match_cpu() {
        let bytes = std::fs::read(tenta_test_models::path("nemochonk/index.bin")).unwrap();
        let (words, tail) = bytes.as_chunks::<4>();
        assert!(tail.is_empty());
        let mut data = words.iter().copied();
        let mut scalar = || f64::from(f32::from_le_bytes(data.next().unwrap()));
        let weights = std::array::from_fn(|_| scalar());
        let query = std::array::from_fn(|_| std::array::from_fn(|_| scalar()));
        let scores: Vec<_> = (0..8192)
            .map(|_| index_score(&query, &std::array::from_fn(|_| scalar()), weights).unwrap())
            .collect();
        let mut max_error = 0f64;
        for &score in &scores[..7415] {
            let error = (score - scalar()).abs();
            assert!(error < 1e-6);
            max_error = max_error.max(error);
        }
        for _ in 7415..8192 {
            assert_eq!(scalar(), f64::NEG_INFINITY);
        }
        let mut expected: Vec<_> = data.map(|x| u32::from_le_bytes(x) as usize).collect();
        assert_eq!(expected.len(), 2048);
        expected.sort_unstable();
        let mut sorted = scores[..7415].to_vec();
        sorted.sort_unstable_by(|a, b| b.total_cmp(a));
        let margin = sorted[2047] - sorted[2048];
        assert!(margin > 2. * max_error);
        for parts in [1, 2, 3, 4, 8] {
            let slices = (0..parts)
                .map(|i| &scores[i * 8192 / parts..(i + 1) * 8192 / parts])
                .collect::<Vec<_>>();
            assert_eq!(sparse_positions(&slices, 7415).unwrap(), expected);
        }
        eprintln!("indexer maximum error {max_error} selection margin {margin}");
    }

    #[test]
    fn reject_unknown_empty_misaligned_and_inexact_weight_rows() {
        let reg = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
        assert!(decode_weight_row(&reg, 100, &[0; 66], &mut [0.; 256]).is_err());
        assert!(decode_weight_row(&reg, 16, &[], &mut []).is_err());
        assert!(decode_weight_row(&reg, 16, &[0; 66], &mut [0.; 255]).is_err());
        for len in [65, 67, 132] {
            assert!(decode_weight_row(&reg, 16, &vec![0; len], &mut [0.; 256]).is_err());
        }
        let mut row = [0.; 256];
        decode_weight_row(&reg, 16, &[0; 66], &mut row).unwrap();
        assert!(row.iter().all(|&x| x == 0.));
    }

    #[test]
    #[ignore = "reads the sampled target weights and ggml CPU rows"]
    fn all_sampled_weight_rows_match_external_values() {
        use sha2::{Digest, Sha256};
        let reg = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
        let root = std::path::Path::new(tenta_test_models::path("rows"));
        let manifest = std::fs::read_to_string(root.join("rows.tsv")).unwrap();
        let mut total = 0;
        let mut signed_zeros = 0;
        for line in manifest.lines() {
            let fields: Vec<_> = line.split('\t').collect();
            let [file, code, _, width, _, length, digest] = fields.as_slice() else {
                panic!("bad test manifest")
            };
            let source = std::fs::read(root.join(file)).unwrap();
            let bytes: [u8; 32] = Sha256::digest(&source).into();
            assert_eq!(bytes.map(|b| format!("{b:02x}")).concat(), *digest);
            assert_eq!(source.len(), length.parse::<usize>().unwrap());
            let expected = std::fs::read(root.join(format!("{file}.f32"))).unwrap();
            let mut row = vec![0.; width.parse().unwrap()];
            decode_weight_row(&reg, code.parse().unwrap(), &source, &mut row).unwrap();
            assert_eq!(expected.len(), row.len() * 4);
            for (i, (&x, y)) in row.iter().zip(expected.as_chunks::<4>().0).enumerate() {
                assert!(x.is_finite());
                let expected = f32::from_le_bytes(*y);
                assert_eq!(x, expected, "{file} at {i}");
                if x.to_bits() != expected.to_bits() {
                    // ggml's integer codebook loses the E2M1 negative zero.
                    assert_eq!(*code, "39");
                    let packed = source[(i / 32) * 17 + 1 + i % 16];
                    assert_eq!((packed >> ((i % 32 / 16) * 4)) & 15, 8);
                    assert_eq!(x.to_bits(), (-0.0f32).to_bits());
                    assert_eq!(expected.to_bits(), 0);
                    signed_zeros += 1;
                }
            }
            total += row.len();
        }
        assert_eq!(manifest.lines().count(), 25);
        assert_eq!(total, 134144);
        assert_eq!(signed_zeros, 1325);
    }

    #[test]
    #[ignore = "reads the full pinned DFlash2 source and projection fixture"]
    fn five_tap_projection_matches_separate_numpy_partials() {
        use crate::safetensors::{ReferenceSafetensors, StoredType};
        use sha2::{Digest, Sha256};
        let path = std::path::Path::new(tenta_test_models::path("dflash"));
        let mut sha = Sha256::new();
        use std::io::Read;
        let mut file = std::fs::File::open(path.join("model.safetensors")).unwrap();
        let mut buffer = vec![0; 1 << 20];
        loop {
            let count = file.read(&mut buffer).unwrap();
            if count == 0 {
                break;
            }
            sha.update(&buffer[..count]);
        }
        let digest: [u8; 32] = sha.finalize().into();
        assert_eq!(
            digest.map(|b| format!("{b:02x}")).concat(),
            "7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1"
        );
        let model = ReferenceSafetensors::open(path).unwrap();
        assert_eq!(model.config_f64("rms_norm_eps").unwrap(), 1e-6);
        for name in ["fc.weight", "hidden_norm.weight"] {
            assert_eq!(model.tensor(name).unwrap().stored, StoredType::Bf16);
        }
        let matrix = model.read("fc.weight", &[3072, 15360]).unwrap();
        let gain = model.vector("hidden_norm.weight", 3072).unwrap();
        let bytes = std::fs::read(path.join("projection.bin")).unwrap();
        assert_eq!(bytes.len(), 15360 * 4 + 3072 * 8);
        let (raw, expected) = bytes.split_at(15360 * 4);
        let input: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let mut readouts =
            std::array::from_fn(|i| ([0, 10, 19, 29, 39][i], &input[i * 3072..(i + 1) * 3072]));
        let output = draft_context(readouts, &matrix, &gain).unwrap();
        let mut max_error = 0f64;
        for (x, &word) in output.iter().zip(expected.as_chunks::<8>().0) {
            let error = (x - f64::from_le_bytes(word)).abs();
            assert!(error < 1e-10);
            max_error = max_error.max(error);
        }
        eprintln!("projection maximum error {max_error}");
        readouts.swap(0, 4);
        assert!(draft_context(readouts, &matrix, &gain).is_none());
    }
}

#[cfg(test)]
#[path = "nemochonk_forward.rs"]
mod forward;

#[cfg(test)]
#[path = "nemochonk_draft.rs"]
mod draft;
