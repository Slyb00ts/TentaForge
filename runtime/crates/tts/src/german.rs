// =============================================================================
// File: german.rs
// Description: German text to the phoneme string a Piper de_DE voice reads, by rules and a short list of function words: German spelling is regular enough that no dictionary is shipped.
// Example: let phonemes = GermanPhonemizer.phonemize("Guten Tag, wie geht es Ihnen?");
// =============================================================================

//! **Every rule here is ours**, derived from German orthography and checked against a reference
//! phonemizer used as a black box by `evidence/TF-P02-082/phonemizer/compare.py`: the letters and
//! digraphs, vowel length from the consonants that follow, final devoicing, the ich- and ach-sounds,
//! `sp`/`st` at the start of a stem, the reduced endings (`-e`, `-en`, `-er`), the unstressed
//! prefixes, and first-syllable stress with the foreign endings that take it last. The symbols are
//! the ones the reference writes for German (`ɑː`, `ɔø`, `ɾ` after a vowel, `ɜ` for `-er`), because
//! the Piper German voices were trained on them.

/// German text to Piper phonemes.
#[derive(Clone, Copy, Debug, Default)]
pub struct GermanPhonemizer;

#[derive(Clone, Debug)]
enum Kind {
    /// A vowel: its short and long sound, and whether the spelling forces length.
    Vowel {
        short: &'static str,
        long: &'static str,
        forced_long: bool,
        fixed: bool,
    },
    /// A consonant sound: how many consonants it weighs for the vowel before it.
    Consonant { weight: u8 },
}

#[derive(Clone, Debug)]
struct Tok {
    ph: String,
    kind: Kind,
    /// The letter that began it, for the rules that read the spelling.
    letter: char,
}

fn vowel(short: &'static str, long: &'static str, forced_long: bool, letter: char) -> Tok {
    Tok {
        ph: short.to_owned(),
        kind: Kind::Vowel {
            short,
            long,
            forced_long,
            fixed: false,
        },
        letter,
    }
}

fn fixed(ph: &'static str, letter: char) -> Tok {
    Tok {
        ph: ph.to_owned(),
        kind: Kind::Vowel {
            short: ph,
            long: ph,
            forced_long: false,
            fixed: true,
        },
        letter,
    }
}

fn consonant(ph: &str, weight: u8, letter: char) -> Tok {
    Tok {
        ph: ph.to_owned(),
        kind: Kind::Consonant { weight },
        letter,
    }
}

fn is_vowel_letter(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y' | 'ä' | 'ö' | 'ü')
}

/// Words the rules would get wrong or that carry no stress, with their phonemes.
const WORDS: [(&str, &str); 52] = [
    ("der", "dɛɾ"),
    ("die", "diː"),
    ("das", "das"),
    ("den", "deːn"),
    ("dem", "deːm"),
    ("des", "dɛs"),
    ("und", "ʊnt"),
    ("ist", "ɪst"),
    ("es", "ɛs"),
    ("ein", "aɪn"),
    ("mit", "mɪt"),
    ("in", "ɪn"),
    ("im", "ɪm"),
    ("am", "am"),
    ("an", "an"),
    ("zu", "tsuː"),
    ("zur", "tsuːɾ"),
    ("auf", "aʊf"),
    ("für", "fyːɾ"),
    ("von", "fɔn"),
    ("vor", "fˌɔɾ"),
    ("mir", "miːɾ"),
    ("wir", "viːɾ"),
    ("er", "ɛɾ"),
    ("sie", "ziː"),
    ("ich", "ɪç"),
    ("wo", "vˌoː"),
    ("bei", "baɪ"),
    ("als", "als"),
    ("hat", "hat"),
    ("wie", "viː"),
    ("nach", "nɑːx"),
    ("um", "ʊm"),
    ("auch", "aʊx"),
    ("nicht", "nɪçt"),
    ("aber", "ˌɑːbɜ"),
    ("oder", "ˈoːdɜ"),
    ("weil", "vˌaɪl"),
    ("gern", "ɡˈɛɾn"),
    ("gerne", "ɡˈɛɾnə"),
    ("uhr", "ˈuːɾ"),
    ("ihnen", "ˌiːnən"),
    ("bitte", "bˈɪtə"),
    ("dass", "das"),
    ("so", "zoː"),
    ("war", "vɑːɾ"),
    ("mein", "maɪn"),
    ("sein", "zaɪn"),
    ("kein", "kaɪn"),
    ("ja", "jɑː"),
    ("nein", "naɪn"),
    ("berlin", "bɛɾlˈiːn"),
];

/// Words whose vowel is long although one consonant sound and a cluster letter follow it.
const LONG_BEFORE_CH: [&str; 6] = ["buch", "kuchen", "tuch", "besuch", "suchen", "fluch"];

fn starts_prefix(word: &str) -> Option<(&'static str, &'static str)> {
    const PREFIXES: [(&str, &str); 7] = [
        ("be", "bə"),
        ("ge", "ɡə"),
        ("ver", "fɛɾ"),
        ("er", "ɛɾ"),
        ("zer", "tsɛɾ"),
        ("ent", "ɛnt"),
        ("emp", "ɛmp"),
    ];
    const KEEP: [&str; 6] = ["gegen", "geben", "geld", "gehen", "gelb", "genug"];
    if KEEP.iter().any(|w| word.starts_with(w)) {
        return None;
    }
    for (spelling, sound) in PREFIXES {
        let Some(rest) = word.strip_prefix(spelling) else {
            continue;
        };
        let mut letters = rest.chars();
        let first = letters.next();
        let second = letters.next();
        let consonant_start = first.is_some_and(|c| c.is_alphabetic() && !is_vowel_letter(c));
        // A liquid or nasal followed by a consonant is a stem (`Berlin`, `gern`), not an onset.
        let stem_cluster = matches!(first, Some('r' | 'l' | 'n' | 'm'))
            && second.is_some_and(|c| !is_vowel_letter(c));
        if consonant_start && !stem_cluster && rest.chars().any(is_vowel_letter) {
            return Some((spelling, sound));
        }
    }
    None
}

/// The tokens of the stem, one sound each.
fn tokens(word: &str, stem_start: bool) -> Vec<Tok> {
    let letters: Vec<char> = word.chars().collect();
    let mut out: Vec<Tok> = Vec::new();
    let mut i = 0;
    while let Some(&c) = letters.get(i) {
        let at = |k: usize| letters.get(i + k).copied();
        let next = at(1);
        let after_vowel = out
            .last()
            .is_some_and(|t| matches!(t.kind, Kind::Vowel { .. }));
        let is_stem_start = out.is_empty() && stem_start;
        let before_vowel = |k: usize| at(k).is_some_and(is_vowel_letter);
        let consumed = match c {
            'a' if next == Some('u') => {
                out.push(fixed("aʊ", c));
                2
            }
            'a' if next == Some('i') => {
                out.push(fixed("aɪ", c));
                2
            }
            'a' if next == Some('a') => {
                out.push(vowel("a", "ɑː", true, c));
                2
            }
            'e' if next == Some('i') || next == Some('y') => {
                out.push(fixed("aɪ", c));
                2
            }
            'e' if next == Some('u') => {
                out.push(fixed("ɔø", c));
                2
            }
            'ä' if next == Some('u') => {
                out.push(fixed("ɔø", c));
                2
            }
            'e' if next == Some('e') => {
                out.push(vowel("ɛ", "eː", true, c));
                2
            }
            'o' if next == Some('o') => {
                out.push(vowel("ɔ", "oː", true, c));
                2
            }
            'i' if next == Some('e') => {
                out.push(fixed("iː", c));
                if at(2) == Some('h') { 3 } else { 2 }
            }
            'a' => {
                out.push(vowel("a", "ɑː", false, c));
                1
            }
            'e' => {
                out.push(vowel("ɛ", "eː", false, c));
                1
            }
            'i' => {
                out.push(vowel("ɪ", "iː", false, c));
                1
            }
            'o' => {
                out.push(vowel("ɔ", "oː", false, c));
                1
            }
            'u' => {
                out.push(vowel("ʊ", "uː", false, c));
                1
            }
            'ä' => {
                out.push(vowel("ɛ", "ɛː", false, c));
                1
            }
            'ö' => {
                out.push(vowel("œ", "øː", false, c));
                1
            }
            'ü' | 'y' => {
                out.push(vowel("ʏ", "yː", false, c));
                1
            }
            'h' if after_vowel => {
                // Silent after a vowel: it lengthens that vowel.
                if let Some(Tok {
                    kind: Kind::Vowel { forced_long, .. },
                    ..
                }) = out.last_mut()
                {
                    *forced_long = true;
                }
                1
            }
            'h' => {
                out.push(consonant("h", 1, c));
                1
            }
            's' if at(1) == Some('c') && at(2) == Some('h') => {
                out.push(consonant("ʃ", 2, c));
                3
            }
            't' if at(1) == Some('s') && at(2) == Some('c') && at(3) == Some('h') => {
                out.push(consonant("tʃ", 2, c));
                4
            }
            'c' if next == Some('h') => {
                let back = out.last().is_some_and(|t| {
                    matches!(t.letter, 'a' | 'o' | 'u') || (t.letter == 'a' && t.ph == "aʊ")
                });
                let after_au = out.last().is_some_and(|t| t.ph == "aʊ");
                let sound = if back || after_au { "x" } else { "ç" };
                if at(2) == Some('s') && !before_vowel(3) {
                    out.push(consonant("k", 1, c));
                    out.push(consonant("s", 1, c));
                    3
                } else {
                    out.push(consonant(sound, 2, c));
                    2
                }
            }
            'c' if next == Some('k') => {
                out.push(consonant("k", 2, c));
                2
            }
            'c' => {
                out.push(consonant(
                    if matches!(next, Some('e' | 'i')) {
                        "ts"
                    } else {
                        "k"
                    },
                    1,
                    c,
                ));
                1
            }
            's' if next == Some('s') => {
                out.push(consonant("s", 2, c));
                2
            }
            'ß' => {
                out.push(consonant("s", 1, c));
                1
            }
            's' if is_stem_start && matches!(next, Some('p' | 't')) => {
                out.push(consonant("ʃ", 1, c));
                1
            }
            's' => {
                let voiced = before_vowel(1) && (out.is_empty() || after_vowel);
                out.push(consonant(if voiced { "z" } else { "s" }, 1, c));
                1
            }
            'p' if next == Some('f') => {
                out.push(consonant("pf", 1, c));
                2
            }
            'p' if next == Some('h') => {
                out.push(consonant("f", 1, c));
                2
            }
            't' if next == Some('h') => {
                out.push(consonant("t", 1, c));
                2
            }
            't' if next == Some('z') => {
                out.push(consonant("ts", 2, c));
                2
            }
            't' if next == Some('i') && at(2) == Some('o') && at(3) == Some('n') => {
                out.push(consonant("ts", 1, c));
                out.push(consonant("j", 1, 'i'));
                1
            }
            'd' if next == Some('t') => {
                out.push(consonant("t", 2, c));
                2
            }
            'n' if next == Some('g') => {
                out.push(consonant("ŋ", 2, c));
                2
            }
            'n' if next == Some('k') => {
                out.push(consonant("ŋ", 1, c));
                1
            }
            'q' => {
                out.push(consonant("k", 1, c));
                out.push(consonant("v", 1, c));
                if next == Some('u') { 2 } else { 1 }
            }
            'z' => {
                out.push(consonant("ts", 1, c));
                1
            }
            'x' => {
                out.push(consonant("k", 1, c));
                out.push(consonant("s", 1, c));
                1
            }
            'v' => {
                out.push(consonant("f", 1, c));
                1
            }
            'w' => {
                out.push(consonant("v", 1, c));
                1
            }
            'j' => {
                out.push(consonant("j", 1, c));
                1
            }
            'r' if next == Some('r') => {
                let between = after_vowel && before_vowel(2);
                out.push(consonant(if between { "r" } else { "ɾ" }, 2, c));
                2
            }
            'r' => {
                let between = after_vowel && before_vowel(1);
                let start = out.is_empty();
                out.push(consonant(if between || start { "r" } else { "ɾ" }, 1, c));
                1
            }
            _ if c.is_alphabetic() => {
                let ph = match c {
                    'b' => "b",
                    'd' => "d",
                    'f' => "f",
                    'g' => "ɡ",
                    'k' => "k",
                    'l' => "l",
                    'm' => "m",
                    'n' => "n",
                    'p' => "p",
                    't' => "t",
                    _ => "",
                };
                if ph.is_empty() {
                    1
                } else if next == Some(c) {
                    out.push(consonant(ph, 2, c));
                    2
                } else {
                    out.push(consonant(ph, 1, c));
                    1
                }
            }
            _ => 1,
        };
        i += consumed.max(1);
    }
    out
}

fn voiceless(ph: &str) -> bool {
    matches!(
        ph,
        "t" | "s" | "k" | "p" | "f" | "ʃ" | "ç" | "x" | "ts" | "tʃ" | "pf"
    )
}

/// Final devoicing: `b d g` end a syllable before a voiceless sound or the word end.
fn devoice(tokens: &mut [Tok]) {
    for index in 0..tokens.len() {
        let next_ph = tokens.get(index + 1).map(|t| t.ph.clone());
        let ends = match next_ph.as_deref() {
            None => true,
            Some(next) => voiceless(next),
        };
        if let Some(token) = tokens.get_mut(index)
            && ends
        {
            let swapped = match token.ph.as_str() {
                "b" => "p",
                "d" => "t",
                "ɡ" => "k",
                other => other,
            }
            .to_owned();
            token.ph = swapped;
        }
    }
}

/// Nucleus positions: the indexes of vowel tokens.
fn nuclei(tokens: &[Tok]) -> Vec<usize> {
    tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| matches!(t.kind, Kind::Vowel { .. }))
        .map(|(i, _)| i)
        .collect()
}

/// The weight of the consonants between `index` and the next vowel (or the end), and whether the
/// word ends there.
fn following(tokens: &[Tok], index: usize) -> (u8, bool) {
    let mut weight = 0_u8;
    for token in tokens.iter().skip(index + 1) {
        match token.kind {
            Kind::Vowel { .. } => return (weight, false),
            Kind::Consonant { weight: w } => weight = weight.saturating_add(w),
        }
    }
    (weight, true)
}

/// The endings that take the stress last.
const LAST_STRESS: [&str; 7] = ["ieren", "ität", "tion", "eur", "ei", "in", "ur"];

fn render_word(word: &str) -> String {
    if let Some((_, ph)) = WORDS.iter().find(|(w, _)| *w == word) {
        return (*ph).to_owned();
    }
    let prefix = starts_prefix(word);
    let stem = prefix.map_or(word, |(spelling, _)| {
        word.strip_prefix(spelling).unwrap_or(word)
    });
    let mut toks = tokens(stem, true);
    let mut front: Vec<Tok> = Vec::new();
    if let Some((_, sound)) = prefix {
        front.push(fixed(sound_static(sound), 'e'));
    }
    devoice(&mut toks);
    // Endings: -ig → ɪç, -chen → çən.
    if stem.len() > 3 && stem.ends_with("ig") {
        let at = toks.len().saturating_sub(2);
        if toks.len() >= 2 {
            toks.truncate(at);
            toks.push(fixed("ɪ", 'i'));
            toks.push(consonant("ç", 1, 'g'));
        }
    }
    let all_nuclei = nuclei(&toks);
    let syllables = all_nuclei.len() + usize::from(prefix.is_some());
    let stress_at = if LAST_STRESS
        .iter()
        .any(|ending| word.len() > ending.len() + 2 && word.ends_with(ending))
        && syllables >= 3
    {
        all_nuclei.last().copied()
    } else {
        all_nuclei.first().copied()
    };
    // Reduce the unstressed ending.
    let last_nucleus = all_nuclei.last().copied();
    let mut reduce: Option<(usize, bool)> = None;
    if let Some(last) = last_nucleus
        && Some(last) != stress_at
        && toks.get(last).is_some_and(|t| {
            t.letter == 'e'
                && t.ph == "ɛ"
                && matches!(
                    t.kind,
                    Kind::Vowel {
                        forced_long: false,
                        ..
                    }
                )
        })
    {
        let tail: Vec<&str> = toks.iter().skip(last + 1).map(|t| t.ph.as_str()).collect();
        let swallowed = matches!(
            tail.as_slice(),
            [] | ["n"] | ["m"] | ["s"] | ["t"] | ["l"] | ["n", "s"] | ["s", "t"] | ["n", "t", "s"]
        );
        if swallowed {
            reduce = Some((last, false));
        } else if matches!(tail.as_slice(), ["ɾ"] | ["ɾ", "t"]) {
            reduce = Some((last, true));
        }
    }
    if let Some((index, to_er)) = reduce {
        if to_er {
            if let Some(token) = toks.get_mut(index) {
                *token = fixed("ɜ", 'e');
            }
            // The `r` is the vowel's; a following `t` stays.
            if toks.get(index + 2).is_some() {
                toks.remove(index + 1);
            } else {
                toks.truncate(index + 1);
            }
        } else if let Some(token) = toks.get_mut(index) {
            *token = fixed("ə", 'e');
        }
    }
    let mut out = String::new();
    for token in &front {
        out.push_str(&token.ph);
    }
    let stress_in_stem = stress_at;
    for index in 0..toks.len() {
        let Some(token) = toks.get(index) else {
            continue;
        };
        if let Kind::Vowel {
            short,
            long,
            forced_long,
            fixed,
        } = &token.kind
        {
            if Some(index) == stress_in_stem {
                out.push('ˈ');
            }
            if *fixed {
                out.push_str(&token.ph);
                continue;
            }
            let (weight, ends) = following(&toks, index);
            let stressed = Some(index) == stress_in_stem;
            let ch_exception = LONG_BEFORE_CH.contains(&word);
            let long_vowel = *forced_long
                || (stressed
                    && (weight == 0
                        || (weight == 1 && ends)
                        || (weight == 1 && !ends)
                        || ch_exception));
            // A vowel at the end of the word before nothing: `a o u i` long, as the reference says.
            let word_final = ends && weight == 0;
            out.push_str(if long_vowel || (word_final && stressed) {
                long
            } else {
                short
            });
        } else {
            out.push_str(&token.ph);
        }
    }
    out
}

/// The static form of a prefix sound.
fn sound_static(sound: &str) -> &'static str {
    match sound {
        "bə" => "bə",
        "ɡə" => "ɡə",
        "fɛɾ" => "fɛɾ",
        "ɛɾ" => "ɛɾ",
        "tsɛɾ" => "tsɛɾ",
        "ɛnt" => "ɛnt",
        _ => "ɛmp",
    }
}

impl GermanPhonemizer {
    /// The phoneme string for `text`: words by rule, `, . ; : ! ?` kept, everything else a space.
    #[must_use]
    pub fn phonemize(&self, text: &str) -> String {
        let mut out = String::new();
        let mut word = String::new();
        for c in text.chars().chain(std::iter::once(' ')) {
            if c.is_alphabetic() {
                word.extend(c.to_lowercase());
                continue;
            }
            if !word.is_empty() {
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push_str(&render_word(&std::mem::take(&mut word)));
            }
            if matches!(c, ',' | '.' | ';' | ':' | '!' | '?') {
                out.push(c);
                out.push(' ');
            }
        }
        out.trim_end().to_owned()
    }
}
