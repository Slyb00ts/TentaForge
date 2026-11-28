// =============================================================================
// File: english.rs
// Description: English text to the phoneme string a Piper en_US voice reads: a CMU pronouncing dictionary lookup, our own letter-to-sound rules for words it lacks, number reading and punctuation.
// Example: let phonemes = EnglishPhonemizer::bundled().phonemize("Hello world.");
// =============================================================================

//! **The pronunciations are CMUdict's** (Carnegie Mellon University, BSD-2-Clause; see
//! `THIRD_PARTY_NOTICES.md`); **every rule here is ours**: the ARPAbet to IPA table, the stress
//! placement, the flap, the weak forms of function words, the suffix fallbacks and the
//! letter-to-sound rules. The phoneme alphabet is the one the Piper voices were trained on; where our
//! output and a reference phonemizer's differ, the evidence tool in `evidence/TF-P02-082/phonemizer/`
//! counts it.

use std::collections::HashMap;

/// The dictionary shipped with the crate.
const CMUDICT: &str = include_str!("../data/cmudict.dict");

/// One ARPAbet phone of a pronunciation and its stress (0 none, 1 primary, 2 secondary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Phone {
    base: &'static str,
    stress: u8,
}

/// English text to Piper phonemes.
pub struct EnglishPhonemizer {
    words: HashMap<String, Vec<Phone>>,
}

const ARPA: [&str; 39] = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G", "HH",
    "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH", "T", "TH", "UH",
    "UW", "V", "W", "Y", "Z", "ZH",
];

fn arpa(symbol: &str) -> Option<&'static str> {
    ARPA.iter().find(|candidate| **candidate == symbol).copied()
}

fn is_vowel(base: &str) -> bool {
    matches!(
        base,
        "AA" | "AE"
            | "AH"
            | "AO"
            | "AW"
            | "AY"
            | "EH"
            | "ER"
            | "EY"
            | "IH"
            | "IY"
            | "OW"
            | "OY"
            | "UH"
            | "UW"
    )
}

fn parse_pronunciation(field: &str) -> Option<Vec<Phone>> {
    field
        .split_whitespace()
        .map(|token| {
            let digits = token.trim_end_matches(|c: char| c.is_ascii_digit());
            let stress = token
                .get(digits.len()..)
                .and_then(|d| d.parse::<u8>().ok())
                .unwrap_or(0);
            arpa(digits).map(|base| Phone { base, stress })
        })
        .collect()
}

/// Function words a speaker does not stress: they take no stress mark.
const WEAK: [&str; 35] = [
    "the", "a", "an", "of", "to", "and", "or", "is", "was", "for", "in", "on", "at", "as", "by",
    "from", "with", "that", "than", "but", "be", "been", "are", "were", "i", "my", "he", "you",
    "we", "they", "can", "do", "his", "her", "your",
];

fn ipa_of(phone: Phone, previous: Option<Phone>, next: Option<Phone>) -> String {
    let weak = phone.stress == 0;
    let r_follows = next.is_some_and(|n| n.base == "R");
    let plain = match phone.base {
        "AA" => "ɑː",
        "AE" => "æ",
        "AH" => {
            if weak {
                "ə"
            } else {
                "ʌ"
            }
        }
        "AO" => "ɔː",
        "AW" => "aʊ",
        "AY" => "aɪ",
        "B" => "b",
        "CH" => "tʃ",
        "D" => "d",
        "DH" => "ð",
        "EH" => "ɛ",
        "ER" => {
            if weak {
                "ɚ"
            } else {
                "ɜː"
            }
        }
        "EY" => "eɪ",
        "F" => "f",
        "G" => "ɡ",
        "HH" => "h",
        "IH" => "ɪ",
        "IY" => {
            if weak && next.is_none() {
                "i"
            } else {
                "iː"
            }
        }
        "JH" => "dʒ",
        "K" => "k",
        "L" => "l",
        "M" => "m",
        "N" => "n",
        "NG" => "ŋ",
        "OW" => "oʊ",
        "OY" => "ɔɪ",
        "P" => "p",
        "R" => "ɹ",
        "S" => "s",
        "SH" => "ʃ",
        "T" => {
            let flap = previous.is_some_and(|p| is_vowel(p.base) && p.stress > 0)
                && next.is_some_and(|n| is_vowel(n.base) && n.stress == 0);
            if flap { "ɾ" } else { "t" }
        }
        "TH" => "θ",
        "UH" => "ʊ",
        "UW" => "uː",
        "V" => "v",
        "W" => "w",
        "Y" => "j",
        "Z" => "z",
        "ZH" => "ʒ",
        _ => "",
    };
    // Before an r the long vowels are plain: "car" is /kɑːɹ/, and the r is kept by the next phone.
    let _ = r_follows;
    plain.to_owned()
}

fn render(phones: &[Phone], stressed: bool) -> String {
    let mut out = String::new();
    for (index, phone) in phones.iter().enumerate() {
        if is_vowel(phone.base) && stressed {
            match phone.stress {
                1 => out.push('ˈ'),
                2 => out.push('ˌ'),
                _ => {}
            }
        }
        let previous = index.checked_sub(1).and_then(|i| phones.get(i)).copied();
        out.push_str(&ipa_of(*phone, previous, phones.get(index + 1).copied()));
    }
    out
}

impl EnglishPhonemizer {
    /// The phonemizer over the bundled dictionary.
    #[must_use]
    pub fn bundled() -> Self {
        Self::from_dictionary(CMUDICT)
    }

    /// A phonemizer over `cmudict.dict`-format text: `word PH1 PH2 ...`, comments after `#`. The
    /// first pronunciation of a word wins.
    #[must_use]
    pub fn from_dictionary(text: &str) -> Self {
        let mut words = HashMap::new();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("");
            let Some((word, rest)) = line.split_once(' ') else {
                continue;
            };
            if word.contains('(') {
                continue;
            }
            if let Some(phones) = parse_pronunciation(rest) {
                words.entry(word.to_owned()).or_insert(phones);
            }
        }
        Self { words }
    }

    fn lookup(&self, word: &str) -> Option<Vec<Phone>> {
        if let Some(found) = self.words.get(word) {
            return Some(found.clone());
        }
        // Inflections the dictionary does not list: the plural / third person / possessive s, the
        // past tense and the participle, each from the stem's pronunciation.
        let suffixed = |stem: &str, suffix: &[Phone]| {
            self.words.get(stem).map(|phones| {
                let mut all = phones.clone();
                all.extend_from_slice(suffix);
                all
            })
        };
        let weak = |base| Phone { base, stress: 0 };
        let voiceless = |p: &Phone| matches!(p.base, "P" | "T" | "K" | "F" | "TH");
        let sibilant = |p: &Phone| matches!(p.base, "S" | "Z" | "SH" | "ZH" | "CH" | "JH");
        if let Some(stem) = word.strip_suffix("'s").or_else(|| word.strip_suffix('s')) {
            let stem = stem.trim_end_matches('\'');
            if let Some(phones) = self.words.get(stem) {
                let last = phones.last()?;
                let tail: Vec<Phone> = if sibilant(last) {
                    vec![weak("IH"), weak("Z")]
                } else if voiceless(last) {
                    vec![weak("S")]
                } else {
                    vec![weak("Z")]
                };
                return suffixed(stem, &tail);
            }
        }
        if let Some(stem) = word.strip_suffix("ed") {
            for candidate in [stem.to_owned(), format!("{stem}e")] {
                if let Some(phones) = self.words.get(&candidate) {
                    let last = phones.last()?;
                    let tail: Vec<Phone> = if matches!(last.base, "T" | "D") {
                        vec![weak("IH"), weak("D")]
                    } else if voiceless(last) || matches!(last.base, "S" | "SH" | "CH") {
                        vec![weak("T")]
                    } else {
                        vec![weak("D")]
                    };
                    return suffixed(&candidate, &tail);
                }
            }
        }
        if let Some(stem) = word.strip_suffix("ing") {
            for candidate in [stem.to_owned(), format!("{stem}e")] {
                if self.words.contains_key(&candidate) {
                    return suffixed(&candidate, &[weak("IH"), weak("NG")]);
                }
            }
        }
        if let Some(stem) = word.strip_suffix("ly")
            && self.words.contains_key(stem)
        {
            return suffixed(stem, &[weak("L"), weak("IY")]);
        }
        None
    }

    /// The phonemes of one lower-case word.
    fn word(&self, word: &str) -> String {
        // Weak forms a speaker says in running speech, which the dictionary's careful ones are not.
        match word {
            "to" => return "tə".to_owned(),
            "a" => return "ɐ".to_owned(),
            "was" => return "wʌz".to_owned(),
            "and" => return "ænd".to_owned(),
            _ => {}
        }
        let phones = self.lookup(word).unwrap_or_else(|| spell_out(word));
        render(&phones, !WEAK.contains(&word))
    }

    /// The phoneme string for `text`: words by dictionary, digits read as words, the punctuation a
    /// voice pauses on (`, . ; : ! ?`) kept, everything else a space.
    #[must_use]
    pub fn phonemize(&self, text: &str) -> String {
        let mut out = String::new();
        let mut word = String::new();
        let flush = |word: &mut String, out: &mut String, this: &Self| {
            if word.is_empty() {
                return;
            }
            let lower = word.to_lowercase();
            let lower = lower.trim_matches('\'');
            if lower.chars().all(|c| c.is_ascii_digit()) {
                for spoken in number_words(lower) {
                    push_word(out, &this.word(&spoken));
                }
            } else if !lower.is_empty() {
                push_word(out, &this.word(lower));
            }
            word.clear();
        };
        for c in text.chars() {
            if c.is_alphanumeric() || c == '\'' || c == '’' {
                word.push(if c == '’' { '\'' } else { c });
            } else {
                flush(&mut word, &mut out, self);
                if matches!(c, ',' | '.' | ';' | ':' | '!' | '?') {
                    while out.ends_with(' ') {
                        out.pop();
                    }
                    out.push(c);
                    out.push(' ');
                }
            }
        }
        flush(&mut word, &mut out, self);
        out.trim_end().to_owned()
    }
}

fn push_word(out: &mut String, phonemes: &str) {
    if !out.is_empty() && !out.ends_with(' ') {
        out.push(' ');
    }
    out.push_str(phonemes);
}

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

/// A non-negative integer of digits read as English words (digit by digit past nine digits).
fn number_words(digits: &str) -> Vec<String> {
    let spelled = |text: &str| text.split(' ').map(str::to_owned).collect::<Vec<_>>();
    let Ok(n) = digits.parse::<u64>() else {
        return digits
            .chars()
            .filter_map(|c| c.to_digit(10))
            .filter_map(|d| ONES.get(d as usize))
            .map(|w| (*w).to_owned())
            .collect();
    };
    if digits.len() > 9 {
        return digits
            .chars()
            .filter_map(|c| c.to_digit(10))
            .filter_map(|d| ONES.get(d as usize))
            .map(|w| (*w).to_owned())
            .collect();
    }
    fn below_thousand(n: u64, out: &mut Vec<String>) {
        let hundreds = n / 100;
        let rest = n % 100;
        if let Some(h) = ONES.get(hundreds as usize).filter(|_| hundreds > 0) {
            out.push((*h).to_owned());
            out.push("hundred".to_owned());
        }
        if rest > 0 && rest < 20 {
            if let Some(w) = ONES.get(rest as usize) {
                out.push((*w).to_owned());
            }
        } else if rest >= 20 {
            if let Some(t) = TENS.get((rest / 10) as usize) {
                out.push((*t).to_owned());
            }
            if let Some(o) = ONES
                .get((rest % 10) as usize)
                .filter(|_| !rest.is_multiple_of(10))
            {
                out.push((*o).to_owned());
            }
        }
    }
    if n == 0 {
        return spelled("zero");
    }
    let mut out = Vec::new();
    for (scale, name) in [(1_000_000, "million"), (1_000, "thousand"), (1, "")] {
        let group = (n / scale) % 1000;
        if group > 0 {
            below_thousand(group, &mut out);
            if !name.is_empty() {
                out.push(name.to_owned());
            }
        }
    }
    out
}

/// Letter-to-sound for a word the dictionary lacks: our own rules, a vowel and consonant at a time.
/// The first vowel carries the primary stress.
fn spell_out(word: &str) -> Vec<Phone> {
    let letters: Vec<char> = word.chars().filter(|c| c.is_ascii_lowercase()).collect();
    let at = |i: usize| letters.get(i).copied();
    let mut bases: Vec<&'static str> = Vec::new();
    let mut i = 0;
    while let Some(c) = at(i) {
        let next = at(i + 1);
        let pair: String = [c, next.unwrap_or(' ')].iter().collect();
        let (phones, used): (&[&str], usize) = match pair.as_str() {
            "th" => (&["TH"], 2),
            "sh" => (&["SH"], 2),
            "ch" => (&["CH"], 2),
            "ph" => (&["F"], 2),
            "wh" => (&["W"], 2),
            "ck" => (&["K"], 2),
            "ng" => (&["NG"], 2),
            "qu" => (&["K", "W"], 2),
            "ee" | "ea" => (&["IY"], 2),
            "oo" => (&["UW"], 2),
            "ai" | "ay" => (&["EY"], 2),
            "oa" | "ow" => (&["OW"], 2),
            "ou" => (&["AW"], 2),
            "oi" | "oy" => (&["OY"], 2),
            "au" | "aw" => (&["AO"], 2),
            "er" | "ir" | "ur" => (&["ER"], 2),
            "ar" => (&["AA", "R"], 2),
            "or" => (&["AO", "R"], 2),
            _ => match c {
                'a' => (&["AE"], 1),
                'e' => {
                    if next.is_none() && i > 0 {
                        (&[], 1)
                    } else {
                        (&["EH"], 1)
                    }
                }
                'i' => (&["IH"], 1),
                'o' => (&["AA"], 1),
                'u' => (&["AH"], 1),
                'y' => {
                    if i == 0 {
                        (&["Y"], 1)
                    } else {
                        (&["IH"], 1)
                    }
                }
                'b' => (&["B"], 1),
                'c' => {
                    if matches!(next, Some('e' | 'i' | 'y')) {
                        (&["S"], 1)
                    } else {
                        (&["K"], 1)
                    }
                }
                'd' => (&["D"], 1),
                'f' => (&["F"], 1),
                'g' => {
                    if matches!(next, Some('e' | 'i' | 'y')) {
                        (&["JH"], 1)
                    } else {
                        (&["G"], 1)
                    }
                }
                'h' => (&["HH"], 1),
                'j' => (&["JH"], 1),
                'k' => (&["K"], 1),
                'l' => (&["L"], 1),
                'm' => (&["M"], 1),
                'n' => (&["N"], 1),
                'p' => (&["P"], 1),
                'q' => (&["K"], 1),
                'r' => (&["R"], 1),
                's' => (&["S"], 1),
                't' => (&["T"], 1),
                'v' => (&["V"], 1),
                'w' => (&["W"], 1),
                'x' => (&["K", "S"], 1),
                'z' => (&["Z"], 1),
                _ => (&[], 1),
            },
        };
        for p in phones {
            if let Some(base) = arpa(p) {
                bases.push(base);
            }
        }
        i += used;
    }
    let mut stressed = false;
    bases
        .into_iter()
        .map(|base| {
            let stress = if is_vowel(base) && !stressed {
                stressed = true;
                1
            } else {
                0
            };
            Phone { base, stress }
        })
        .collect()
}
