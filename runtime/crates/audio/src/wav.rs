// =============================================================================
// File: wav.rs
// Description: A bounded RIFF/WAVE reader: PCM 8/16/24/32-bit and IEEE float 32/64, checked against the limits before any sample is allocated.
// Example: let pcm = tenta_audio::wav::decode(&bytes, &tenta_audio::Limits::default())?;
// =============================================================================

use crate::AudioError;

/// **The bounds an upload is held to, all checked before decoding allocates** (the contract's §2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    /// The most upload bytes read.
    pub max_bytes: usize,
    /// The longest decoded duration, in seconds.
    pub max_seconds: f64,
    /// The most channels.
    pub max_channels: u16,
    /// The lowest sample rate read.
    pub min_rate: u32,
    /// The highest sample rate read.
    pub max_rate: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_bytes: 256 << 20,
            max_seconds: 30.0 * 60.0,
            max_channels: 8,
            min_rate: 8_000,
            max_rate: 192_000,
        }
    }
}

/// Decoded samples, interleaved by channel, as `f32` in `[-1, 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Pcm {
    /// Samples per second per channel.
    pub sample_rate: u32,
    /// The channel count.
    pub channels: u16,
    /// Interleaved samples.
    pub samples: Vec<f32>,
}

const TAG_PCM: u16 = 1;
const TAG_FLOAT: u16 = 3;
const TAG_EXTENSIBLE: u16 = 0xFFFE;

struct Format {
    tag: u16,
    channels: u16,
    rate: u32,
    block_align: u16,
    bits: u16,
}

fn le16(bytes: &[u8], at: usize) -> Option<u16> {
    let end = at.checked_add(2)?;
    Some(u16::from_le_bytes(bytes.get(at..end)?.try_into().ok()?))
}

fn le32(bytes: &[u8], at: usize) -> Option<u32> {
    let end = at.checked_add(4)?;
    Some(u32::from_le_bytes(bytes.get(at..end)?.try_into().ok()?))
}

/// **Reads a WAV file**: the `fmt ` and `data` chunks, in either order past the RIFF header, any other chunk
/// skipped (a chunk is padded to an even size). A `data` size larger than the bytes present (a stream
/// written before its length was known) is read to the end of the file.
///
/// # Errors
///
/// [`AudioError`] for every check that fails, in the order the file is read; nothing is allocated for samples
/// until the limits have passed.
pub fn decode(bytes: &[u8], limits: &Limits) -> Result<Pcm, AudioError> {
    if bytes.len() > limits.max_bytes {
        return Err(AudioError::TooLarge);
    }
    if bytes.get(0..4) != Some(b"RIFF") || bytes.get(8..12) != Some(b"WAVE") {
        return Err(AudioError::Unreadable("no RIFF/WAVE header"));
    }
    let mut format: Option<Format> = None;
    let mut data: Option<&[u8]> = None;
    let mut at = 12_usize;
    while at.checked_add(8).is_some_and(|end| end <= bytes.len()) {
        let id = bytes.get(at..at + 4).unwrap_or_default();
        let size = le32(bytes, at + 4).unwrap_or(0) as usize;
        let body = at + 8;
        let present = bytes.len() - body;
        if id == b"fmt " {
            if size < 16 || size > present {
                return Err(AudioError::Unreadable("a truncated fmt chunk"));
            }
            let mut tag = le16(bytes, body).unwrap_or(0);
            if tag == TAG_EXTENSIBLE {
                if size < 40 {
                    return Err(AudioError::Unreadable("a truncated extensible fmt chunk"));
                }
                tag = le16(bytes, body + 24).unwrap_or(0);
            }
            format = Some(Format {
                tag,
                channels: le16(bytes, body + 2).unwrap_or(0),
                rate: le32(bytes, body + 4).unwrap_or(0),
                block_align: le16(bytes, body + 12).unwrap_or(0),
                bits: le16(bytes, body + 14).unwrap_or(0),
            });
        } else if id == b"data" {
            data = bytes.get(body..body + size.min(present));
            if format.is_some() {
                break;
            }
        }
        let advance = size.checked_add(size & 1).and_then(|n| n.checked_add(8));
        match advance.and_then(|n| at.checked_add(n)) {
            Some(next) => at = next,
            None => break,
        }
    }
    let format = format.ok_or(AudioError::Unreadable("no fmt chunk"))?;
    let data = data.ok_or(AudioError::Unreadable("no data chunk"))?;
    admit(&format, limits)?;
    let frame_bytes = usize::from(format.block_align);
    let frames = data.len() / frame_bytes;
    if frames as f64 / f64::from(format.rate) > limits.max_seconds {
        return Err(AudioError::TooLong);
    }
    let width = usize::from(format.bits / 8);
    let used = frames * frame_bytes;
    let samples = data
        .get(..used)
        .unwrap_or_default()
        .chunks_exact(width)
        .map(|word| sample(&format, word))
        .collect();
    Ok(Pcm {
        sample_rate: format.rate,
        channels: format.channels,
        samples,
    })
}

fn admit(format: &Format, limits: &Limits) -> Result<(), AudioError> {
    if format.channels == 0 {
        return Err(AudioError::Unreadable("zero channels"));
    }
    if format.channels > limits.max_channels {
        return Err(AudioError::TooManyChannels(format.channels));
    }
    if format.rate < limits.min_rate || format.rate > limits.max_rate {
        return Err(AudioError::SampleRate(format.rate));
    }
    let supported = match (format.tag, format.bits) {
        (TAG_PCM, 8 | 16 | 24 | 32) | (TAG_FLOAT, 32 | 64) => true,
        (TAG_PCM | TAG_FLOAT, _) => false,
        _ => {
            return Err(AudioError::Unsupported(
                "a compressed or unknown format tag",
            ));
        }
    };
    if !supported {
        return Err(AudioError::Unsupported("a bit depth"));
    }
    if usize::from(format.block_align)
        != usize::from(format.channels) * usize::from(format.bits / 8)
    {
        return Err(AudioError::Unreadable(
            "a block alignment that is not channels x width",
        ));
    }
    Ok(())
}

fn sample(format: &Format, word: &[u8]) -> f32 {
    let at = |n: usize| word.get(n).copied().unwrap_or(0);
    match (format.tag, format.bits) {
        (TAG_PCM, 8) => (f32::from(at(0)) - 128.0) / 128.0,
        (TAG_PCM, 16) => f32::from(i16::from_le_bytes([at(0), at(1)])) / 32_768.0,
        (TAG_PCM, 24) => {
            let value = i32::from_le_bytes([0, at(0), at(1), at(2)]) >> 8;
            value as f32 / 8_388_608.0
        }
        (TAG_PCM, _) => {
            (f64::from(i32::from_le_bytes([at(0), at(1), at(2), at(3)])) / 2_147_483_648.0) as f32
        }
        (_, 32) => finite(f32::from_le_bytes([at(0), at(1), at(2), at(3)])),
        _ => finite(
            f64::from_le_bytes([at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7)]) as f32,
        ),
    }
}

/// A float sample that is not a number is silence: it would otherwise reach the logarithm.
fn finite(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}
