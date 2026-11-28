// =============================================================================
// File: config.rs
// Description: A Piper voice's `.onnx.json`: sample rate, default scales, the phoneme to id map, and the id sequence a phoneme string becomes.
// Example: let config = PiperConfig::parse(&std::fs::read_to_string("voice.onnx.json")?)?;
// =============================================================================

use std::collections::BTreeMap;

use crate::{TtsRefusal, refuse};

/// The voice's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct PiperConfig {
    pub sample_rate: u32,
    pub noise_scale: f32,
    pub length_scale: f32,
    pub noise_w: f32,
    pub num_symbols: usize,
    pub num_speakers: usize,
    /// The espeak voice the phonemes come from (`en-us`).
    pub espeak_voice: String,
    /// Phoneme (one Unicode scalar, as text) to ids.
    pub phoneme_ids: BTreeMap<String, Vec<u32>>,
}

/// A parsed JSON value, just enough for a voice config.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ConfigJson {
    Object(Vec<(String, ConfigJson)>),
    Array(Vec<ConfigJson>),
    Text(String),
    Number(f64),
    Other,
}

/// Parses a JSON text (nesting at most 16 deep).
pub(crate) fn parse_json(text: &str) -> Result<ConfigJson, TtsRefusal> {
    Parser {
        bytes: text.as_bytes(),
        at: 0,
        depth: 0,
    }
    .value()
}

impl ConfigJson {
    pub(crate) fn get(&self, key: &str) -> Option<&ConfigJson> {
        match self {
            Self::Object(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub(crate) fn number(&self) -> Option<f64> {
        if let Self::Number(value) = self {
            Some(*value)
        } else {
            None
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    at: usize,
    depth: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        while self.bytes.get(self.at).is_some_and(u8::is_ascii_whitespace) {
            self.at += 1;
        }
    }

    fn eat(&mut self, byte: u8) -> Result<(), TtsRefusal> {
        self.space();
        if self.bytes.get(self.at) == Some(&byte) {
            self.at += 1;
            Ok(())
        } else {
            refuse(format!(
                "the config JSON: expected `{}` at {}",
                byte as char, self.at
            ))
        }
    }

    fn string(&mut self) -> Result<String, TtsRefusal> {
        self.eat(b'"')?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(byte) = self.bytes.get(self.at).copied() else {
                return refuse("the config JSON: a string that does not end");
            };
            self.at += 1;
            match byte {
                b'"' => break,
                b'\\' => {
                    let Some(escape) = self.bytes.get(self.at).copied() else {
                        return refuse("the config JSON: a string that does not end");
                    };
                    self.at += 1;
                    match escape {
                        b'n' => out.push(b'\n'),
                        b't' => out.push(b'\t'),
                        b'r' => out.push(b'\r'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.at..self.at + 4)
                                .and_then(|h| std::str::from_utf8(h).ok())
                                .and_then(|h| u32::from_str_radix(h, 16).ok());
                            self.at += 4;
                            let mut scalar = hex.unwrap_or(0xFFFD);
                            // A surrogate pair is two escapes.
                            if (0xD800..0xDC00).contains(&scalar)
                                && self.bytes.get(self.at..self.at + 2) == Some(b"\\u")
                            {
                                let low = self
                                    .bytes
                                    .get(self.at + 2..self.at + 6)
                                    .and_then(|h| std::str::from_utf8(h).ok())
                                    .and_then(|h| u32::from_str_radix(h, 16).ok())
                                    .unwrap_or(0);
                                self.at += 6;
                                scalar = 0x10000
                                    + ((scalar - 0xD800) << 10)
                                    + (low.wrapping_sub(0xDC00) & 0x3FF);
                            }
                            let ch = char::from_u32(scalar).unwrap_or('\u{FFFD}');
                            let mut buffer = [0_u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buffer).as_bytes());
                        }
                        other => out.push(other),
                    }
                }
                other => out.push(other),
            }
        }
        String::from_utf8(out)
            .map_err(|_| TtsRefusal("the config JSON: a string that is not UTF-8".to_owned()))
    }

    fn value(&mut self) -> Result<ConfigJson, TtsRefusal> {
        self.space();
        self.depth += 1;
        if self.depth > 16 {
            return refuse("the config JSON nests too deeply");
        }
        let value =
            match self.bytes.get(self.at).copied() {
                Some(b'{') => {
                    self.at += 1;
                    let mut members = Vec::new();
                    loop {
                        self.space();
                        if self.bytes.get(self.at) == Some(&b'}') {
                            self.at += 1;
                            break;
                        }
                        if !members.is_empty() {
                            self.eat(b',')?;
                        }
                        let key = self.string()?;
                        self.eat(b':')?;
                        members.push((key, self.value()?));
                    }
                    ConfigJson::Object(members)
                }
                Some(b'[') => {
                    self.at += 1;
                    let mut items = Vec::new();
                    loop {
                        self.space();
                        if self.bytes.get(self.at) == Some(&b']') {
                            self.at += 1;
                            break;
                        }
                        if !items.is_empty() {
                            self.eat(b',')?;
                        }
                        items.push(self.value()?);
                    }
                    ConfigJson::Array(items)
                }
                Some(b'"') => ConfigJson::Text(self.string()?),
                Some(_) => {
                    let start = self.at;
                    while self.bytes.get(self.at).is_some_and(|b| {
                        !matches!(b, b',' | b'}' | b']') && !b.is_ascii_whitespace()
                    }) {
                        self.at += 1;
                    }
                    let word = std::str::from_utf8(self.bytes.get(start..self.at).unwrap_or(&[]))
                        .unwrap_or("");
                    word.parse::<f64>()
                        .map_or(ConfigJson::Other, ConfigJson::Number)
                }
                None => return refuse("the config JSON ends inside a value"),
            };
        self.depth -= 1;
        Ok(value)
    }
}

impl PiperConfig {
    /// Parses a voice config.
    pub fn parse(text: &str) -> Result<Self, TtsRefusal> {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            at: 0,
            depth: 0,
        };
        let root = parser.value()?;
        let number = |path: &[&str], default: f64| -> f64 {
            let mut at = Some(&root);
            for key in path {
                at = at.and_then(|v| v.get(key));
            }
            at.and_then(ConfigJson::number).unwrap_or(default)
        };
        let Some(ConfigJson::Object(map)) = root.get("phoneme_id_map") else {
            return refuse("the config has no phoneme_id_map");
        };
        let mut phoneme_ids = BTreeMap::new();
        for (phoneme, ids) in map {
            let ConfigJson::Array(ids) = ids else {
                return refuse("a phoneme_id_map entry that is not a list");
            };
            phoneme_ids.insert(
                phoneme.clone(),
                ids.iter()
                    .filter_map(|i| i.number())
                    .map(|n| n as u32)
                    .collect(),
            );
        }
        let espeak_voice = match root.get("espeak").and_then(|e| e.get("voice")) {
            Some(ConfigJson::Text(voice)) => voice.clone(),
            _ => String::new(),
        };
        Ok(Self {
            sample_rate: number(&["audio", "sample_rate"], 22_050.0) as u32,
            noise_scale: number(&["inference", "noise_scale"], 0.667) as f32,
            length_scale: number(&["inference", "length_scale"], 1.0) as f32,
            noise_w: number(&["inference", "noise_w"], 0.8) as f32,
            num_symbols: number(&["num_symbols"], 256.0) as usize,
            num_speakers: number(&["num_speakers"], 1.0) as usize,
            espeak_voice,
            phoneme_ids,
        })
    }

    /// The id sequence of a phoneme string: BOS, then each phoneme's ids each followed by a pad,
    /// then EOS. A character the voice has no id for is refused.
    pub fn ids(&self, phonemes: &str) -> Result<Vec<usize>, TtsRefusal> {
        let one = |symbol: &str| -> Result<&[u32], TtsRefusal> {
            self.phoneme_ids
                .get(symbol)
                .map(Vec::as_slice)
                .ok_or_else(|| TtsRefusal(format!("the voice has no id for `{symbol}`")))
        };
        let (bos, pad, eos) = (one("^")?, one("_")?, one("$")?);
        let mut ids: Vec<usize> = bos.iter().map(|i| *i as usize).collect();
        let mut buffer = [0_u8; 4];
        for ch in phonemes.chars() {
            let symbol: &str = ch.encode_utf8(&mut buffer);
            for id in one(symbol)? {
                ids.push(*id as usize);
            }
            ids.extend(pad.iter().map(|i| *i as usize));
        }
        ids.extend(eos.iter().map(|i| *i as usize));
        if ids.iter().any(|id| *id >= self.num_symbols) {
            return refuse("an id outside the voice's symbols");
        }
        Ok(ids)
    }
}
