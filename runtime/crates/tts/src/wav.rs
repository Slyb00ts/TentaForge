// =============================================================================
// File: wav.rs
// Description: A 16-bit mono PCM WAVE writer for synthesised samples.
// Example: let bytes = tenta_tts::wav::encode_pcm16(&samples, 22_050);
// =============================================================================

/// The samples (`[-1, 1]`, clipped) as a RIFF/WAVE file of 16-bit mono PCM.
#[must_use]
pub fn encode_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(&header_pcm16(Some((samples.len() * 2) as u32), sample_rate));
    append_pcm16(samples, &mut out);
    out
}

/// **The 44-byte head of a 16-bit mono PCM WAVE file** of `data_bytes` sample bytes; `None` for a file still being
/// written (a stream), whose RIFF and data lengths are `u32::MAX`, as streamed WAVE files say "until the end".
#[must_use]
pub fn header_pcm16(data_bytes: Option<u32>, sample_rate: u32) -> [u8; 44] {
    let (riff, data) = data_bytes.map_or((u32::MAX, u32::MAX), |bytes| (36 + bytes, bytes));
    let mut head = [0_u8; 44];
    let fields: [&[u8]; 12] = [
        b"RIFF",
        &riff.to_le_bytes(),
        b"WAVEfmt ",
        &16_u32.to_le_bytes(),
        &1_u16.to_le_bytes(),
        &1_u16.to_le_bytes(),
        &sample_rate.to_le_bytes(),
        &(sample_rate * 2).to_le_bytes(),
        &2_u16.to_le_bytes(),
        &16_u16.to_le_bytes(),
        b"data",
        &data.to_le_bytes(),
    ];
    let mut at = 0;
    for field in fields {
        if let Some(place) = head.get_mut(at..at + field.len()) {
            place.copy_from_slice(field);
        }
        at += field.len();
    }
    head
}

/// The samples (`[-1, 1]`, clipped) as 16-bit little-endian PCM, appended to `out`.
pub fn append_pcm16(samples: &[f32], out: &mut Vec<u8>) {
    out.reserve(samples.len() * 2);
    for sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&value.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::{encode_pcm16, header_pcm16};

    /// **A streamed WAVE file is the whole file's bytes but its two lengths**, which say "until the end".
    ///
    /// **Mutation caught:** a field of the head moved, or the open head's lengths left at zero.
    #[test]
    fn an_open_head_differs_from_a_whole_file_only_by_its_lengths() {
        let samples = [0.0_f32, 0.5, -1.5];
        let whole = encode_pcm16(&samples, 48_000);
        assert_eq!(whole.len(), 44 + 6);
        assert_eq!(whole.get(..44), Some(&header_pcm16(Some(6), 48_000)[..]));
        let open = header_pcm16(None, 48_000);
        assert_eq!(open.get(4..8), Some(&u32::MAX.to_le_bytes()[..]));
        assert_eq!(open.get(40..44), Some(&u32::MAX.to_le_bytes()[..]));
        assert_eq!(open.get(8..40), whole.get(8..40));
        assert_eq!(whole.get(48..50), Some(&(-32_767_i16).to_le_bytes()[..]));
    }
}
