// =============================================================================
// File: reference.rs
// Description: One case of upstream's VoxCPM2 reference dumps (scripts/voxcpm2/reference_dump.py): its index read without a JSON crate, its tensors as f32, its token ids and seed, and the relative error the comparisons quote.
// Example: let case = ReferenceCase::read(Path::new(".../text.pl03-station.s1234.json"))?; let mu = case.floats("p0000.mu");
// =============================================================================

//! A case is `<case>.bin` (little-endian tensors back to back, `f32` but the token ids `i32`) and `<case>.json`, whose
//! `tensors` list names each tensor's `name`, `offset` and `bytes`, beside the case's `seed`. Upstream's channel-major
//! patches (`latent × frames`) are turned frame-major by [`frame_major`].

use std::collections::HashMap;
use std::path::Path;

use tenta_tts::TtsRefusal;

/// **One dumped case.**
pub struct ReferenceCase {
    bytes: Vec<u8>,
    index: HashMap<String, (usize, usize)>,
    pub seed: u64,
}

/// One field's value of a flat JSON object's text, as written by `json.dump(indent=0)`.
fn field(entry: &str, key: &str) -> Option<String> {
    let at = entry.find(&format!("\"{key}\""))?;
    let rest = entry.get(at + key.len() + 2..)?;
    let rest = rest.trim_start_matches([':', ' ', '\n']);
    let end = rest.find([',', '}', '\n']).unwrap_or(rest.len());
    Some(rest.get(..end)?.trim().trim_matches('"').to_owned())
}

impl ReferenceCase {
    /// Reads `<case>.json` and the `.bin` beside it.
    ///
    /// # Errors
    ///
    /// Either file unreadable.
    pub fn read(json: &Path) -> Result<Self, TtsRefusal> {
        let text = std::fs::read_to_string(json)
            .map_err(|error| TtsRefusal(format!("{}: {error}", json.display())))?;
        let bytes = std::fs::read(json.with_extension("bin"))
            .map_err(|error| TtsRefusal(format!("{}: {error}", json.display())))?;
        let mut index = HashMap::new();
        for entry in text.split('{').skip(1) {
            if let (Some(name), Some(offset), Some(length)) = (
                field(entry, "name"),
                field(entry, "offset").and_then(|v| v.parse().ok()),
                field(entry, "bytes").and_then(|v| v.parse().ok()),
            ) {
                index.insert(name, (offset, length));
            }
        }
        let seed = field(&text, "seed")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        Ok(Self { bytes, index, seed })
    }

    /// The tensor `name`'s values, empty where the case holds none.
    #[must_use]
    pub fn floats(&self, name: &str) -> Vec<f32> {
        self.index
            .get(name)
            .and_then(|(offset, length)| self.bytes.get(*offset..offset + length))
            .map(|bytes| {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The case's text token ids (upstream's tokenizer, `audio_start` not included).
    #[must_use]
    pub fn ids(&self) -> Vec<u32> {
        self.floats("token_ids")
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }
}

/// `|a - b| / |b|`, NaN where the lengths differ.
#[must_use]
pub fn error(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return f64::NAN;
    }
    let (mut diff, mut norm) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        diff += f64::from(x - y).powi(2);
        norm += f64::from(*y).powi(2);
    }
    (diff / norm.max(1e-30)).sqrt()
}

/// Upstream's channel-major patch (`width × frames`) frame-major (`frames × width`).
#[must_use]
pub fn frame_major(channel_major: &[f32], frames: usize) -> Vec<f32> {
    let width = channel_major.len() / frames.max(1);
    (0..channel_major.len())
        .map(|e| {
            channel_major
                .get((e % width.max(1)) * frames + e / width.max(1))
                .copied()
                .unwrap_or(0.0)
        })
        .collect()
}
