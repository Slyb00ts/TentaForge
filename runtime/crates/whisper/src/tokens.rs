// =============================================================================
// File: tokens.rs
// Description: The special-token ids of each Whisper vocabulary size, the language table, and the token sequence a window starts with.
// Example: let prompt = layout.start_sequence(Some("pl"), Task::Transcribe, false)?;
// =============================================================================

/// The language codes in token order (the 99 of every multilingual model, then `yue` for large-v3).
pub const LANGUAGES: [&str; 100] = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su", "yue",
];

/// The language names in token order, as the answer's `language` field spells them (lower case, as the reference's).
pub const LANGUAGE_NAMES: [&str; 100] = [
    "english",
    "chinese",
    "german",
    "spanish",
    "russian",
    "korean",
    "french",
    "japanese",
    "portuguese",
    "turkish",
    "polish",
    "catalan",
    "dutch",
    "arabic",
    "swedish",
    "italian",
    "indonesian",
    "hindi",
    "finnish",
    "vietnamese",
    "hebrew",
    "ukrainian",
    "greek",
    "malay",
    "czech",
    "romanian",
    "danish",
    "hungarian",
    "tamil",
    "norwegian",
    "thai",
    "urdu",
    "croatian",
    "bulgarian",
    "lithuanian",
    "latin",
    "maori",
    "malayalam",
    "welsh",
    "slovak",
    "telugu",
    "persian",
    "latvian",
    "bengali",
    "serbian",
    "azerbaijani",
    "slovenian",
    "kannada",
    "estonian",
    "macedonian",
    "breton",
    "basque",
    "icelandic",
    "armenian",
    "nepali",
    "mongolian",
    "bosnian",
    "kazakh",
    "albanian",
    "swahili",
    "galician",
    "marathi",
    "punjabi",
    "sinhala",
    "khmer",
    "shona",
    "yoruba",
    "somali",
    "afrikaans",
    "occitan",
    "georgian",
    "belarusian",
    "tajik",
    "sindhi",
    "gujarati",
    "amharic",
    "yiddish",
    "lao",
    "uzbek",
    "faroese",
    "haitian creole",
    "pashto",
    "turkmen",
    "nynorsk",
    "maltese",
    "sanskrit",
    "luxembourgish",
    "myanmar",
    "tibetan",
    "tagalog",
    "malagasy",
    "assamese",
    "tatar",
    "hawaiian",
    "lingala",
    "hausa",
    "bashkir",
    "javanese",
    "sundanese",
    "cantonese",
];

/// The decoder's context, in tokens.
pub const DECODER_CONTEXT: usize = 448;
/// Seconds a timestamp token advances by.
pub const TIME_PRECISION: f64 = 0.02;

/// What the decoder is asked to produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    /// The speech in its own language.
    Transcribe,
    /// The speech in English.
    Translate,
}

/// Why a token sequence could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// A vocabulary size no Whisper model has.
    VocabularySize(usize),
    /// A language code the vocabulary has no token for.
    Language,
    /// A language or a translation asked of an English-only model.
    EnglishOnly,
}

impl core::fmt::Display for LayoutError {
    fn fmt(&self, out: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::VocabularySize(n) => {
                write!(out, "{n} is not the vocabulary size of a Whisper model")
            }
            Self::Language => write!(out, "the language is not one this model knows"),
            Self::EnglishOnly => write!(
                out,
                "an English-only model takes no language and no translation"
            ),
        }
    }
}

impl std::error::Error for LayoutError {}

/// **The special tokens of one vocabulary**, derived from its size as whisper.cpp and the reference tokenizer
/// derive them: 51,864 is English-only, 51,865 multilingual with 99 languages, 51,866 large-v3 with 100.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenLayout {
    /// The vocabulary size.
    pub n_vocab: usize,
    /// The languages the vocabulary has tokens for (zero for English-only).
    pub languages: usize,
    /// End of text.
    pub eot: u32,
    /// Start of transcript.
    pub sot: u32,
    /// The translate task token.
    pub translate: u32,
    /// The transcribe task token.
    pub transcribe: u32,
    /// Start of language-model text (tinydiarize speaker turns).
    pub sot_lm: u32,
    /// Start of previous text.
    pub sot_prev: u32,
    /// The no-speech token.
    pub no_speech: u32,
    /// No timestamps.
    pub no_timestamps: u32,
    /// `<|0.00|>`: the first timestamp token.
    pub timestamp_begin: u32,
}

impl TokenLayout {
    /// The layout of a vocabulary of `n_vocab` tokens.
    ///
    /// # Errors
    ///
    /// [`LayoutError::VocabularySize`] for a size that is none of 51,864 to 51,866.
    pub const fn from_vocab_size(n_vocab: usize) -> Result<Self, LayoutError> {
        // The English-only vocabulary keeps the 99 language slots unused, so its task tokens sit where the
        // multilingual model's do, one id lower.
        let (languages, slots, eot) = match n_vocab {
            51_864 => (0, 99, 50_256),
            51_865 => (99, 99, 50_257),
            51_866 => (100, 100, 50_257),
            _ => return Err(LayoutError::VocabularySize(n_vocab)),
        };
        let sot = eot + 1;
        let translate = sot + 1 + slots;
        Ok(Self {
            n_vocab,
            languages,
            eot,
            sot,
            translate,
            transcribe: translate + 1,
            sot_lm: translate + 2,
            sot_prev: translate + 3,
            no_speech: translate + 4,
            no_timestamps: translate + 5,
            timestamp_begin: translate + 6,
        })
    }

    /// Whether the vocabulary has language tokens.
    #[must_use]
    pub const fn is_multilingual(&self) -> bool {
        self.languages > 0
    }

    /// The token of a language code, if the vocabulary has one.
    #[must_use]
    pub fn language_token(&self, code: &str) -> Option<u32> {
        let index = LANGUAGES
            .iter()
            .take(self.languages)
            .position(|known| *known == code)?;
        Some(self.sot + 1 + index as u32)
    }

    /// The code of a language token.
    #[must_use]
    pub fn language_code(&self, token: u32) -> Option<&'static str> {
        let index = token.checked_sub(self.sot + 1)? as usize;
        if index >= self.languages {
            return None;
        }
        LANGUAGES.get(index).copied()
    }

    /// The language tokens, as a range of ids.
    #[must_use]
    pub const fn language_tokens(&self) -> core::ops::Range<u32> {
        (self.sot + 1)..(self.sot + 1 + self.languages as u32)
    }

    /// Seconds a timestamp token stands for, or `None` for a token that is not one.
    #[must_use]
    pub fn timestamp_seconds(&self, token: u32) -> Option<f64> {
        token
            .checked_sub(self.timestamp_begin)
            .map(|n| f64::from(n) * TIME_PRECISION)
    }

    /// **The sequence a window's decoding starts with**: `<|startoftranscript|>`, then for a multilingual model the
    /// language and the task, then `<|notimestamps|>` when timestamps are off.
    ///
    /// # Errors
    ///
    /// [`LayoutError::Language`] for an unknown code and [`LayoutError::EnglishOnly`] for a language or a translation
    /// asked of an English-only model. A multilingual model with no language given gets none (the host detects it
    /// first and asks again with the code).
    pub fn start_sequence(
        &self,
        language: Option<&str>,
        task: Task,
        timestamps: bool,
    ) -> Result<Vec<u32>, LayoutError> {
        let mut out = vec![self.sot];
        if self.is_multilingual() {
            let language = language.ok_or(LayoutError::Language)?;
            out.push(self.language_token(language).ok_or(LayoutError::Language)?);
            out.push(match task {
                Task::Transcribe => self.transcribe,
                Task::Translate => self.translate,
            });
        } else if language.is_some_and(|code| code != "en") || task == Task::Translate {
            return Err(LayoutError::EnglishOnly);
        }
        if !timestamps {
            out.push(self.no_timestamps);
        }
        Ok(out)
    }

    /// **The prompt with the previous text**: `<|startofprev|>`, the last `DECODER_CONTEXT / 2 - 1` tokens of
    /// `previous` as they were decoded (timestamp tokens included, as the reference keeps them), then `start`.
    #[must_use]
    pub fn with_previous_text(&self, previous: &[u32], start: &[u32]) -> Vec<u32> {
        let keep = DECODER_CONTEXT / 2 - 1;
        let tail = previous
            .get(previous.len().saturating_sub(keep)..)
            .unwrap_or_default();
        let mut out = Vec::with_capacity(1 + tail.len() + start.len());
        out.push(self.sot_prev);
        out.extend_from_slice(tail);
        out.extend_from_slice(start);
        out
    }
}
