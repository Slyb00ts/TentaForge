// =============================================================================
// File: polish.rs
// Description: Polish text to the phoneme string a Piper pl_PL voice reads, by rules alone: Polish spelling is regular, so no dictionary is shipped.
// Example: let phonemes = PolishPhonemizer.phonemize("Dzień dobry.");
// =============================================================================

//! **Every rule here is ours**, derived from the orthography and checked against a reference
//! phonemizer used as a black box by `evidence/TF-P02-082/phonemizer/compare.py`: the letters and
//! digraphs, the palatalising `i`, the nasal vowels and their assimilation, voicing assimilation and
//! final devoicing inside a word, and penultimate stress with the small unstressed words.

/// Polish text to Piper phonemes.
#[derive(Clone, Copy, Debug, Default)]
pub struct PolishPhonemizer;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Vowel,
    Voiced,
    Voiceless,
    Sonorant,
}

#[derive(Clone, Debug)]
struct Seg {
    ph: String,
    kind: Kind,
    /// A sibilant or affricate that is already palatal: a following `i` before a vowel adds nothing.
    soft: bool,
}

fn seg(ph: &str, kind: Kind) -> Seg {
    Seg {
        ph: ph.to_owned(),
        kind,
        soft: false,
    }
}

fn soft(ph: &str, kind: Kind) -> Seg {
    Seg {
        ph: ph.to_owned(),
        kind,
        soft: true,
    }
}

fn is_vowel_letter(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y' | 'ą' | 'ę' | 'ó')
}

/// The voiced and voiceless member of each obstruent pair.
const PAIRS: [(&str, &str); 10] = [
    ("b", "p"),
    ("d", "t"),
    ("ɡ", "k"),
    ("v", "f"),
    ("z", "s"),
    ("ʒ", "ʃ"),
    ("ʑ", "ɕ"),
    ("dz", "ts"),
    ("dʒ", "tʃ"),
    ("dʑ", "tɕ"),
];

fn partner(seg: &Seg, to_voiced: bool) -> Option<String> {
    let (bare, palatal) = seg
        .ph
        .strip_suffix('ʲ')
        .map_or((seg.ph.as_str(), false), |b| (b, true));
    PAIRS.iter().find_map(|(voiced, voiceless)| {
        let (from, to) = if to_voiced {
            (*voiceless, *voiced)
        } else {
            (*voiced, *voiceless)
        };
        (bare == from).then(|| format!("{to}{}", if palatal { "ʲ" } else { "" }))
    })
}

fn nasal_vowel(letter: char, next: Option<char>) -> Vec<Seg> {
    let (oral, nasal) = if letter == 'ą' {
        ("ɔ", "ɔ̃")
    } else {
        ("ɛ", "ɛ̃")
    };
    let vowel = |ph: &str| seg(ph, Kind::Vowel);
    let with = |tail: &str| vec![vowel(oral), seg(tail, Kind::Sonorant)];
    match next {
        Some('p' | 'b') => with("m"),
        Some('t' | 'd' | 'c') => with("n"),
        Some('k' | 'g') => with("ŋ"),
        Some('ć' | 'ś' | 'ź') => with("ɲ"),
        Some('ł' | 'l') => vec![vowel(oral)],
        None if letter == 'ę' => vec![vowel(oral)],
        _ => vec![vowel(nasal)],
    }
}

fn word_segments(word: &str) -> Vec<Seg> {
    let letters: Vec<char> = word.chars().collect();
    let mut out: Vec<Seg> = Vec::new();
    let mut i = 0;
    while let Some(&c) = letters.get(i) {
        let at = |k: usize| letters.get(i + k).copied();
        let next_is_vowel = |k: usize| at(k).is_some_and(is_vowel_letter);
        let pair: String = [c, at(1).unwrap_or(' ')].iter().collect();
        let triple: String = [c, at(1).unwrap_or(' '), at(2).unwrap_or(' ')]
            .iter()
            .collect();
        // Palatal series: a soft sibilant plus `i` before a vowel is the soft consonant alone.
        let palatal = |base: &str, kind: Kind, i_at: usize, out: &mut Vec<Seg>| -> usize {
            out.push(soft(base, kind));
            if !next_is_vowel(i_at + 1) {
                out.push(seg("i", Kind::Vowel));
            }
            i_at + 1
        };
        let consumed = if letters
            .get(i..i + 4)
            .is_some_and(|w| w.iter().collect::<String>() == "szcz")
        {
            out.push(seg("ʃ", Kind::Voiceless));
            out.push(seg("tʃ", Kind::Voiceless));
            4
        } else if triple == "dzi" {
            palatal("dʑ", Kind::Voiced, 2, &mut out)
        } else if triple == "dź" || pair == "dź" {
            out.push(soft("dʑ", Kind::Voiced));
            2
        } else if pair == "dż" {
            out.push(seg("dʒ", Kind::Voiced));
            2
        } else if pair == "dz" {
            out.push(seg("dz", Kind::Voiced));
            2
        } else if pair == "cz" {
            out.push(seg("tʃ", Kind::Voiceless));
            2
        } else if pair == "sz" {
            out.push(seg("ʃ", Kind::Voiceless));
            2
        } else if pair == "rz" {
            out.push(seg("ʒ", Kind::Voiced));
            2
        } else if pair == "ch" {
            out.push(seg("x", Kind::Voiceless));
            2
        } else if pair == "ci" {
            palatal("tɕ", Kind::Voiceless, 1, &mut out)
        } else if pair == "si" {
            palatal("ɕ", Kind::Voiceless, 1, &mut out)
        } else if pair == "zi" {
            palatal("ʑ", Kind::Voiced, 1, &mut out)
        } else if pair == "ni" {
            out.push(seg("ɲ", Kind::Sonorant));
            if next_is_vowel(2) {
                if let Some(last) = out.last_mut() {
                    last.ph.push('ʲ');
                }
                2
            } else {
                out.push(seg("i", Kind::Vowel));
                2
            }
        } else if c == 'i' {
            // Palatalises the consonant before it when a vowel follows, else it is the vowel i.
            let before = out.last().is_some_and(|s| s.kind != Kind::Vowel);
            if next_is_vowel(1) && before {
                if let Some(last) = out.last_mut()
                    && !last.soft
                    && !last.ph.ends_with('ʲ')
                {
                    last.ph.push('ʲ');
                }
            } else {
                out.push(seg("i", Kind::Vowel));
            }
            1
        } else if c == 'ą' || c == 'ę' {
            let next = match (at(1), at(2)) {
                (Some('c' | 's' | 'z'), Some('i')) => Some('ć'),
                (next, _) => next,
            };
            out.extend(nasal_vowel(c, next));
            1
        } else {
            match c {
                'a' => out.push(seg("a", Kind::Vowel)),
                'e' => out.push(seg("ɛ", Kind::Vowel)),
                'o' => out.push(seg("ɔ", Kind::Vowel)),
                'ó' | 'u' => out.push(seg("u", Kind::Vowel)),
                'y' => out.push(seg("ɨ", Kind::Vowel)),
                'b' => out.push(seg("b", Kind::Voiced)),
                'c' => out.push(seg("ts", Kind::Voiceless)),
                'ć' => out.push(soft("tɕ", Kind::Voiceless)),
                'd' => out.push(seg("d", Kind::Voiced)),
                'f' => out.push(seg("f", Kind::Voiceless)),
                'g' => out.push(seg("ɡ", Kind::Voiced)),
                'h' => out.push(seg("x", Kind::Voiceless)),
                'j' => out.push(seg("j", Kind::Sonorant)),
                'k' => out.push(seg("k", Kind::Voiceless)),
                'l' => out.push(seg("l", Kind::Sonorant)),
                'ł' => out.push(seg("w", Kind::Sonorant)),
                'm' => out.push(seg("m", Kind::Sonorant)),
                'n' => out.push(seg(
                    if matches!(at(1), Some('k' | 'g')) {
                        "ŋ"
                    } else {
                        "n"
                    },
                    Kind::Sonorant,
                )),
                'ń' => out.push(soft("ɲ", Kind::Sonorant)),
                'p' => out.push(seg("p", Kind::Voiceless)),
                'q' => out.push(seg("k", Kind::Voiceless)),
                'r' => out.push(seg("r", Kind::Sonorant)),
                's' => out.push(seg("s", Kind::Voiceless)),
                'ś' => out.push(soft("ɕ", Kind::Voiceless)),
                't' => out.push(seg("t", Kind::Voiceless)),
                'v' | 'w' => out.push(seg("v", Kind::Voiced)),
                'x' => {
                    out.push(seg("k", Kind::Voiceless));
                    out.push(seg("s", Kind::Voiceless));
                }
                'z' => out.push(seg("z", Kind::Voiced)),
                'ź' => out.push(soft("ʑ", Kind::Voiced)),
                'ż' => out.push(seg("ʒ", Kind::Voiced)),
                _ => {}
            }
            1
        };
        i += consumed.max(1);
    }
    out
}

/// Voicing assimilation (right to left) and final devoicing; `w` and `rz` first lose their voice
/// after a voiceless obstruent (left to right).
fn assimilate(segments: &mut [Seg]) {
    for index in 1..segments.len() {
        let after_voiceless = segments
            .get(index - 1)
            .is_some_and(|s| s.kind == Kind::Voiceless);
        if after_voiceless
            && let Some(slot) = segments.get_mut(index)
            && matches!(slot.ph.as_str(), "v" | "ʒ")
        {
            slot.ph = if slot.ph == "v" { "f" } else { "ʃ" }.to_owned();
            slot.kind = Kind::Voiceless;
        }
    }
    for index in (0..segments.len()).rev() {
        let next_kind = segments.get(index + 1).map(|s| s.kind);
        let Some(current) = segments.get(index).cloned() else {
            continue;
        };
        if !matches!(current.kind, Kind::Voiced | Kind::Voiceless) {
            continue;
        }
        let to_voiced = match next_kind {
            None => Some(false),
            Some(Kind::Voiced) => Some(true),
            Some(Kind::Voiceless) => Some(false),
            _ => None,
        };
        let Some(to_voiced) = to_voiced else { continue };
        if let Some(changed) = partner(&current, to_voiced)
            && let Some(slot) = segments.get_mut(index)
        {
            slot.ph = changed;
            slot.kind = if to_voiced {
                Kind::Voiced
            } else {
                Kind::Voiceless
            };
        }
    }
}

/// Words that lean on their neighbour and carry no stress.
const CLITICS: [&str; 26] = [
    "w", "z", "na", "do", "się", "a", "i", "o", "u", "że", "by", "co", "po", "ze", "we", "za",
    "dla", "czy", "mi", "mnie", "nie", "nad", "przed", "pod", "bez", "od",
];

fn render_word(word: &str) -> String {
    let mut segments = word_segments(word);
    assimilate(&mut segments);
    let vowels: Vec<usize> = segments
        .iter()
        .enumerate()
        .filter(|(_, s)| s.kind == Kind::Vowel)
        .map(|(i, _)| i)
        .collect();
    let stressed = if CLITICS.contains(&word) {
        None
    } else if vowels.len() >= 2 {
        vowels.get(vowels.len() - 2).copied()
    } else {
        vowels.first().copied()
    };
    let mut out = String::new();
    for (index, segment) in segments.iter().enumerate() {
        if Some(index) == stressed {
            out.push('ˈ');
        }
        out.push_str(&segment.ph);
    }
    out
}

/// Whether a word begins with a voiceless sound (the one-letter prepositions copy its voicing).
fn voiceless_start(word: &str) -> bool {
    [
        "p", "t", "k", "f", "s", "ś", "h", "c", "ć", "ch", "sz", "cz",
    ]
    .iter()
    .any(|start| word.starts_with(start))
}

impl PolishPhonemizer {
    /// The phoneme string for `text`: words by rule, `, . ; : ! ?` kept, everything else a space.
    /// The prepositions `w` and `z` take the voicing of the word after them.
    #[must_use]
    pub fn phonemize(&self, text: &str) -> String {
        // Tokens: a word (lower case) or one punctuation mark.
        let mut tokens: Vec<String> = Vec::new();
        let mut word = String::new();
        for c in text.chars().chain(std::iter::once(' ')) {
            if c.is_alphabetic() {
                word.extend(c.to_lowercase());
                continue;
            }
            if !word.is_empty() {
                tokens.push(std::mem::take(&mut word));
            }
            if matches!(c, ',' | '.' | ';' | ':' | '!' | '?') {
                tokens.push(c.to_string());
            }
        }
        let mut out = String::new();
        for (index, token) in tokens.iter().enumerate() {
            if token.chars().all(|c| !c.is_alphabetic()) {
                while out.ends_with(' ') {
                    out.pop();
                }
                out.push_str(token);
                out.push(' ');
                continue;
            }
            let next = tokens.get(index + 1).map_or("", String::as_str);
            let rendered = match token.as_str() {
                "w" => if voiceless_start(next) { "f" } else { "w" }.to_owned(),
                "z" => if voiceless_start(next) { "s" } else { "z" }.to_owned(),
                other => render_word(other),
            };
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str(&rendered);
        }
        out.trim_end().to_owned()
    }
}
