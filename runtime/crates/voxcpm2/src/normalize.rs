// =============================================================================
// File: normalize.rs
// Description: Polish text spelled out for speech on the host: numbers, spaced thousands, decimals, times, dates, years, phone numbers, units and abbreviations, so the model reads words and never digits.
// Example: assert_eq!(tenta_voxcpm2::normalize::polish("o 14:30"), "o czternastej trzydzieści");
// =============================================================================

//! **Why on the host.** VoxCPM2 reads digits as its training happened to see them: upstream's own output of
//! "1 234 567" was heard back as "1,264 pięcie z 67", a phone number lost a digit, and a date was read as bare digits.
//! What is spelled out here is what a Polish reader says, so the model only reads words.
//!
//! **The grammar kept.** Cardinals in the nominative, with the scale nouns' agreement (`tysiąc`, `tysiące`,
//! `tysięcy`); a unit after a number agrees with it (`1 zł`, `2 zł`, `5 zł`, a fraction's genitive singular);
//! a day before a month's genitive is a genitive ordinal (`17 grudnia`, `siedemnastego grudnia`); a year before `roku`
//! or `r.` is an ordinal, in the locative after `w` and the genitive elsewhere; a clock time is a feminine ordinal
//! hour, `-ej` after `o`, `od`, `do`, `po`, `około` and `godzinie`; a phone number (after a telephone word, or with
//! `+`, or dashes) is read in its own groups. Anything else keeps the nominative, the reading a listener forgives.

/// One piece of the text.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Piece {
    Word(String),
    Digits(String),
    Space(String),
    Mark(char),
}

fn pieces(text: &str) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::new();
    for c in text.chars() {
        let last = out.last_mut();
        match (c, last) {
            (c, Some(Piece::Digits(run))) if c.is_ascii_digit() => run.push(c),
            (c, _) if c.is_ascii_digit() => out.push(Piece::Digits(c.to_string())),
            (c, Some(Piece::Word(word))) if c.is_alphabetic() => word.push(c),
            (c, _) if c.is_alphabetic() => out.push(Piece::Word(c.to_string())),
            (c, Some(Piece::Space(run))) if c.is_whitespace() => run.push(c),
            (c, _) if c.is_whitespace() => out.push(Piece::Space(c.to_string())),
            (c, _) => out.push(Piece::Mark(c)),
        }
    }
    out
}

const ONES: [&str; 20] = [
    "zero",
    "jeden",
    "dwa",
    "trzy",
    "cztery",
    "pięć",
    "sześć",
    "siedem",
    "osiem",
    "dziewięć",
    "dziesięć",
    "jedenaście",
    "dwanaście",
    "trzynaście",
    "czternaście",
    "piętnaście",
    "szesnaście",
    "siedemnaście",
    "osiemnaście",
    "dziewiętnaście",
];
const TENS: [&str; 10] = [
    "",
    "",
    "dwadzieścia",
    "trzydzieści",
    "czterdzieści",
    "pięćdziesiąt",
    "sześćdziesiąt",
    "siedemdziesiąt",
    "osiemdziesiąt",
    "dziewięćdziesiąt",
];
const HUNDREDS: [&str; 10] = [
    "",
    "sto",
    "dwieście",
    "trzysta",
    "czterysta",
    "pięćset",
    "sześćset",
    "siedemset",
    "osiemset",
    "dziewięćset",
];
/// The scales past a thousand: one, two to four, five and more.
const SCALES: [[&str; 3]; 4] = [
    ["tysiąc", "tysiące", "tysięcy"],
    ["milion", "miliony", "milionów"],
    ["miliard", "miliardy", "miliardów"],
    ["bilion", "biliony", "bilionów"],
];

/// A table's word, or nothing past its end (every index here is bounded by its table's own arithmetic).
fn pick(table: &[&'static str], at: usize) -> &'static str {
    table.get(at).copied().unwrap_or("")
}

/// Which of a noun's three counted forms `n` takes: 0 one, 1 two to four (not twelve to fourteen), 2 the rest.
const fn counted_form(n: u64) -> usize {
    if n == 1 {
        0
    } else if matches!(n % 10, 2..=4) && !matches!(n % 100, 12..=14) {
        1
    } else {
        2
    }
}

fn below_thousand(n: u64, words: &mut Vec<&'static str>) {
    let hundreds = (n / 100) as usize;
    let rest = (n % 100) as usize;
    if hundreds > 0 {
        words.push(pick(&HUNDREDS, hundreds));
    }
    if rest >= 20 {
        words.push(pick(&TENS, rest / 10));
        if !rest.is_multiple_of(10) {
            words.push(pick(&ONES, rest % 10));
        }
    } else if rest > 0 {
        words.push(pick(&ONES, rest));
    }
}

/// **A cardinal in the nominative** (`n` below 10^15).
#[must_use]
pub fn cardinal(n: u64) -> String {
    if n == 0 {
        return pick(&ONES, 0).to_owned();
    }
    let mut words = Vec::new();
    let mut groups = Vec::new();
    let mut rest = n;
    while rest > 0 {
        groups.push(rest % 1000);
        rest /= 1000;
    }
    for (scale, group) in groups.iter().enumerate().rev() {
        if *group == 0 {
            continue;
        }
        if scale == 0 {
            below_thousand(*group, &mut words);
        } else {
            if *group != 1 {
                below_thousand(*group, &mut words);
            }
            words.push(
                SCALES
                    .get(scale - 1)
                    .and_then(|forms| forms.get(counted_form(*group)))
                    .copied()
                    .unwrap_or(""),
            );
        }
    }
    words.join(" ")
}

/// A run of digits as a cardinal, digit by digit where it starts with zero or is past the scales.
fn digits_read(run: &str) -> String {
    let leading_zero = run.len() > 1 && run.starts_with('0');
    match run.parse::<u64>() {
        Ok(n) if !leading_zero && n < 1_000_000_000_000_000 => cardinal(n),
        _ => run
            .chars()
            .filter_map(|c| c.to_digit(10))
            .map(|d| pick(&ONES, d as usize))
            .collect::<Vec<_>>()
            .join(" "),
    }
}

/// An ordinal's case and gender.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ordinal {
    MasculineGenitive,
    MasculineLocative,
    FeminineNominative,
    /// The feminine genitive and locative, one form.
    FeminineOblique,
}

const ORDINAL_ONES: [&str; 20] = [
    "zerowy",
    "pierwszy",
    "drugi",
    "trzeci",
    "czwarty",
    "piąty",
    "szósty",
    "siódmy",
    "ósmy",
    "dziewiąty",
    "dziesiąty",
    "jedenasty",
    "dwunasty",
    "trzynasty",
    "czternasty",
    "piętnasty",
    "szesnasty",
    "siedemnasty",
    "osiemnasty",
    "dziewiętnasty",
];
const ORDINAL_TENS: [&str; 10] = [
    "",
    "",
    "dwudziesty",
    "trzydziesty",
    "czterdziesty",
    "pięćdziesiąty",
    "sześćdziesiąty",
    "siedemdziesiąty",
    "osiemdziesiąty",
    "dziewięćdziesiąty",
];
const ORDINAL_HUNDREDS: [&str; 10] = [
    "",
    "setny",
    "dwusetny",
    "trzechsetny",
    "czterechsetny",
    "pięćsetny",
    "sześćsetny",
    "siedemsetny",
    "osiemsetny",
    "dziewięćsetny",
];
const ORDINAL_THOUSANDS: [&str; 10] = [
    "",
    "tysięczny",
    "dwutysięczny",
    "trzytysięczny",
    "czterotysięczny",
    "pięciotysięczny",
    "sześciotysięczny",
    "siedmiotysięczny",
    "ośmiotysięczny",
    "dziewięciotysięczny",
];

/// A masculine nominative ordinal (`-y` or `-i`) in `case`.
fn inflect(word: &str, case: Ordinal) -> String {
    if let Some(stem) = word.strip_suffix('y') {
        let ending = match case {
            Ordinal::MasculineGenitive => "ego",
            Ordinal::MasculineLocative => "ym",
            Ordinal::FeminineNominative => "a",
            Ordinal::FeminineOblique => "ej",
        };
        format!("{stem}{ending}")
    } else if let Some(stem) = word.strip_suffix('i') {
        // drugi, trzeci: the soft stem keeps its `i` before a vowel but in `druga`
        let ending = match case {
            Ordinal::MasculineGenitive => "iego",
            Ordinal::MasculineLocative => "im",
            Ordinal::FeminineNominative if stem.ends_with('c') => "ia",
            Ordinal::FeminineNominative => "a",
            Ordinal::FeminineOblique => "iej",
        };
        format!("{stem}{ending}")
    } else {
        word.to_owned()
    }
}

/// **An ordinal** in `case`: the hundreds and thousands before the last two words stay cardinal, as Polish reads
/// `dwa tysiące dwudziestego szóstego`.
fn ordinal(n: u64, case: Ordinal) -> String {
    let rest = (n % 100) as usize;
    let mut words: Vec<String> = Vec::new();
    if rest == 0 {
        if n == 0 {
            return inflect(pick(&ORDINAL_ONES, 0), case);
        }
        let hundreds = ((n / 100) % 10) as usize;
        if hundreds == 0 && n % 10_000 < 10_000 && (1..10).contains(&(n / 1000)) {
            return inflect(pick(&ORDINAL_THOUSANDS, (n / 1000) as usize), case);
        }
        if n >= 1000 {
            words.push(cardinal(n / 1000 * 1000));
        }
        if hundreds > 0 {
            words.push(inflect(pick(&ORDINAL_HUNDREDS, hundreds), case));
        }
        return words.join(" ");
    }
    if n >= 100 {
        words.push(cardinal(n - rest as u64));
    }
    if rest >= 20 {
        words.push(inflect(pick(&ORDINAL_TENS, rest / 10), case));
        if !rest.is_multiple_of(10) {
            words.push(inflect(pick(&ORDINAL_ONES, rest % 10), case));
        }
    } else {
        words.push(inflect(pick(&ORDINAL_ONES, rest), case));
    }
    words.join(" ")
}

const MONTHS_GENITIVE: [&str; 12] = [
    "stycznia",
    "lutego",
    "marca",
    "kwietnia",
    "maja",
    "czerwca",
    "lipca",
    "sierpnia",
    "września",
    "października",
    "listopada",
    "grudnia",
];

/// A unit after a number: its one, two-to-four and five-and-more forms, and a fraction's form.
fn unit(key: &str) -> Option<[&'static str; 4]> {
    Some(match key {
        "zł" | "pln" => ["złoty", "złote", "złotych", "złotego"],
        "gr" => ["grosz", "grosze", "groszy", "grosza"],
        "km" => ["kilometr", "kilometry", "kilometrów", "kilometra"],
        "m" => ["metr", "metry", "metrów", "metra"],
        "cm" => ["centymetr", "centymetry", "centymetrów", "centymetra"],
        "mm" => ["milimetr", "milimetry", "milimetrów", "milimetra"],
        "kg" => ["kilogram", "kilogramy", "kilogramów", "kilograma"],
        "%" | "proc" => ["procent", "procent", "procent", "procent"],
        "tys" => ["tysiąc", "tysiące", "tysięcy", "tysiąca"],
        "mln" => ["milion", "miliony", "milionów", "miliona"],
        "mld" => ["miliard", "miliardy", "miliardów", "miliarda"],
        "°c" => [
            "stopień Celsjusza",
            "stopnie Celsjusza",
            "stopni Celsjusza",
            "stopnia Celsjusza",
        ],
        "°" => ["stopień", "stopnie", "stopni", "stopnia"],
        "€" | "eur" => ["euro", "euro", "euro", "euro"],
        "$" | "usd" => ["dolar", "dolary", "dolarów", "dolara"],
        "h" => ["godzina", "godziny", "godzin", "godziny"],
        "min" => ["minuta", "minuty", "minut", "minuty"],
        _ => return None,
    })
}

/// An abbreviation (its letters, before its dot where it takes one) and what it says.
fn abbreviation(word: &str, dotted: bool) -> Option<&'static str> {
    Some(match (word, dotted) {
        ("np", true) => "na przykład",
        ("itd", true) => "i tak dalej",
        ("itp", true) => "i tym podobne",
        ("tzn", true) => "to znaczy",
        ("tj", true) => "to jest",
        ("tzw", true) => "tak zwany",
        ("ok", true) => "około",
        ("ul", true) => "ulica",
        ("al", true) => "aleja",
        ("pl", true) => "plac",
        ("os", true) => "osiedle",
        ("tel", true) => "telefon",
        ("prof", true) => "profesor",
        ("inż", true) => "inżynier",
        ("św", true) => "święty",
        ("ks", true) => "ksiądz",
        ("pt", true) => "pod tytułem",
        ("ds", true) => "do spraw",
        ("ws", true) => "w sprawie",
        ("zob", true) => "zobacz",
        ("godz", true) => "godzina",
        ("nr", _) => "numer",
        ("dr", _) => "doktor",
        ("mgr", _) => "magister",
        ("wg", _) => "według",
        _ => return None,
    })
}

/// Words after which a number is a telephone number.
const PHONE_CUES: [&str; 6] = ["numer", "nr", "tel", "telefon", "zadzwoń", "zadzwonić"];
/// Words after which a clock hour takes `-ej`.
const OBLIQUE_HOUR_CUES: [&str; 7] = ["o", "od", "do", "po", "około", "godzinie", "godz"];

struct Reader {
    pieces: Vec<Piece>,
    out: String,
    /// The lowercased words written so far, most recent last.
    said: Vec<String>,
}

impl Reader {
    fn piece(&self, at: usize) -> Option<&Piece> {
        self.pieces.get(at)
    }
    fn digits(&self, at: usize) -> Option<&str> {
        match self.pieces.get(at) {
            Some(Piece::Digits(run)) => Some(run),
            _ => None,
        }
    }
    fn mark(&self, at: usize) -> Option<char> {
        match self.pieces.get(at) {
            Some(Piece::Mark(c)) => Some(*c),
            _ => None,
        }
    }
    fn word(&self, at: usize) -> Option<String> {
        match self.pieces.get(at) {
            Some(Piece::Word(word)) => Some(word.to_lowercase()),
            _ => None,
        }
    }
    /// One plain space (not a line break) at `at`.
    fn gap(&self, at: usize) -> bool {
        matches!(self.pieces.get(at), Some(Piece::Space(run)) if !run.contains('\n'))
    }
    fn recently(&self, cues: &[&str], within: usize) -> bool {
        self.said
            .iter()
            .rev()
            .take(within)
            .any(|word| cues.contains(&word.as_str()))
    }
    fn say(&mut self, words: &str) {
        self.out.push_str(words);
        self.said.extend(words.split(' ').map(str::to_lowercase));
    }

    /// The word after the piece at `at` (past one space), and where it ends.
    fn next_word(&self, at: usize) -> Option<(String, usize)> {
        if self.gap(at) {
            self.word(at + 1).map(|word| (word, at + 2))
        } else {
            self.word(at).map(|word| (word, at + 1))
        }
    }

    /// A phone number from `at`: groups of digits split by single spaces or dashes, read group by group. Taken where a
    /// phone word came just before, the number follows a `+`, or its groups are split by dashes; answers the end.
    fn phone(&mut self, at: usize) -> Option<usize> {
        let plus = at > 0 && self.mark(at - 1) == Some('+');
        let mut groups = vec![self.digits(at)?.to_owned()];
        let mut end = at + 1;
        let mut dashed = false;
        loop {
            let split = if self.gap(end) {
                Some(false)
            } else if self.mark(end) == Some('-') {
                Some(true)
            } else {
                None
            };
            match (split, self.digits(end + 1)) {
                (Some(dash), Some(run)) if run.len() <= 4 => {
                    dashed |= dash;
                    groups.push(run.to_owned());
                    end += 2;
                }
                _ => break,
            }
        }
        let total: usize = groups.iter().map(String::len).sum();
        let cue = self.recently(&PHONE_CUES, 3);
        if groups.len() < 2 || !(7..=13).contains(&total) || !(plus || dashed || cue) {
            return None;
        }
        let read: Vec<String> = groups.iter().map(|run| digits_read(run)).collect();
        if plus {
            // the `+` was written as a mark before the digits
            self.say("plus ");
        }
        let text = read.join(", ");
        self.say(&text);
        Some(end)
    }

    /// Spaced thousands from `at` (`1 234 567`): a first group of one to three digits, then groups of three after
    /// single spaces. Answers the number and the end.
    fn spaced(&self, at: usize) -> Option<(u64, usize)> {
        let first = self.digits(at)?;
        if first.len() > 3 {
            return None;
        }
        let mut text = first.to_owned();
        let mut end = at + 1;
        while self.gap(end) && self.digits(end + 1).is_some_and(|run| run.len() == 3) {
            text.push_str(self.digits(end + 1)?);
            end += 2;
        }
        if end == at + 1 {
            return None;
        }
        // a following digit group of another length: not thousands
        if self.gap(end) && self.digits(end + 1).is_some() {
            return None;
        }
        Some((text.parse().ok()?, end))
    }

    fn read(mut self) -> String {
        let mut at = 0;
        while at < self.pieces.len() {
            at = self.step(at);
        }
        self.out
    }

    /// Reads the piece at `at` and what belongs to it; answers where the next begins.
    fn step(&mut self, at: usize) -> usize {
        let Some(piece) = self.piece(at).cloned() else {
            return at + 1;
        };
        match piece {
            Piece::Digits(run) => self.number(at, &run),
            Piece::Word(word) => self.wording(at, &word),
            Piece::Space(run) => {
                self.out.push_str(&run);
                at + 1
            }
            Piece::Mark('+') if self.digits(at + 1).is_some() => at + 1,
            Piece::Mark('-')
                if self.digits(at + 1).is_some()
                    && (at == 0 || matches!(self.piece(at - 1), Some(Piece::Space(_)))) =>
            {
                self.say("minus ");
                at + 1
            }
            Piece::Mark('%') => {
                self.say("procent");
                at + 1
            }
            Piece::Mark(c) => {
                self.out.push(c);
                at + 1
            }
        }
    }

    fn wording(&mut self, at: usize, word: &str) -> usize {
        let lower = word.to_lowercase();
        // m.in.
        if lower == "m"
            && self.mark(at + 1) == Some('.')
            && self.word(at + 2).as_deref() == Some("in")
            && self.mark(at + 3) == Some('.')
        {
            self.say("między innymi");
            return at + 4;
        }
        let dotted = self.mark(at + 1) == Some('.');
        if let Some(said) = abbreviation(&lower, dotted) {
            let said = if lower == "godz" && self.said.last().is_some_and(|w| w == "o") {
                "godzinie"
            } else {
                said
            };
            let capital = word.chars().next().is_some_and(char::is_uppercase);
            let mut text = said.to_owned();
            if capital {
                let mut chars = text.chars();
                text = chars
                    .next()
                    .map(|c| c.to_uppercase().collect::<String>() + chars.as_str())
                    .unwrap_or_default();
            }
            self.say(&text);
            if dotted {
                // the dot of a closing abbreviation (`itd.`, `itp.`) that also ends the sentence stays; the others stand
                // before a name (`ul. Długa`, `prof. Nowak`), so a capital after them ends nothing
                let closing = matches!(lower.as_str(), "itd" | "itp");
                let ends = closing
                    && match (self.piece(at + 2), self.piece(at + 3)) {
                        (None, _) => true,
                        (Some(Piece::Space(_)), Some(Piece::Word(next))) => {
                            next.chars().next().is_some_and(char::is_uppercase)
                        }
                        _ => false,
                    };
                if ends {
                    self.out.push('.');
                }
                return at + 2;
            }
            return at + 1;
        }
        self.say(word);
        at + 1
    }

    /// A unit after the number that ends at `end` (past one space or none): its form for `count` (`None` a fraction).
    fn unit_after(&mut self, end: usize, count: Option<u64>) -> usize {
        let (key, after) = match self.piece(end) {
            Some(Piece::Mark(c @ ('%' | '€' | '$'))) => (c.to_string(), end + 1),
            Some(Piece::Mark('°')) => {
                if self.word(end + 1).as_deref() == Some("c") {
                    ("°c".to_owned(), end + 2)
                } else {
                    ("°".to_owned(), end + 1)
                }
            }
            _ => {
                let gap = usize::from(self.gap(end));
                match self.piece(end + gap) {
                    Some(Piece::Mark(c @ ('%' | '€' | '$'))) => (c.to_string(), end + gap + 1),
                    Some(Piece::Mark('°')) if self.word(end + gap + 1).as_deref() == Some("c") => {
                        ("°c".to_owned(), end + gap + 2)
                    }
                    Some(Piece::Word(word)) => {
                        let lower = word.to_lowercase();
                        // a unit word stands alone: not the start of a longer word
                        (lower, end + gap + 1)
                    }
                    _ => return end,
                }
            }
        };
        let Some(forms) = unit(&key) else {
            return end;
        };
        // `m` and `h` and `min` only before a word's end that is not a letter run of its own
        let mut after = after;
        if matches!(key.as_str(), "proc" | "tys") && self.mark(after) == Some('.') {
            after += 1;
        }
        let form = match count {
            Some(n) => pick(&forms, counted_form(n)),
            None => pick(&forms, 3),
        };
        self.say(" ");
        self.say(form);
        after
    }

    fn number(&mut self, at: usize, run: &str) -> usize {
        // a phone number
        if let Some(end) = self.phone(at) {
            return end;
        }
        // a numeric date: 17.12.2026
        if run.len() <= 2
            && self.mark(at + 1) == Some('.')
            && self.digits(at + 2).is_some_and(|m| m.len() <= 2)
            && self.mark(at + 3) == Some('.')
            && self.digits(at + 4).is_some_and(|y| y.len() == 4)
        {
            let day: u64 = run.parse().unwrap_or(0);
            let month: usize = self
                .digits(at + 2)
                .and_then(|m| m.parse().ok())
                .unwrap_or(0);
            let year: u64 = self
                .digits(at + 4)
                .and_then(|y| y.parse().ok())
                .unwrap_or(0);
            if (1..=31).contains(&day) && (1..=12).contains(&month) {
                let mut end = at + 5;
                // a written `r.` is the `roku` said
                if let Some((word, after)) = self.next_word(end)
                    && (word == "r" && self.mark(after) == Some('.') || word == "roku")
                {
                    end = if word == "r" { after + 1 } else { after };
                }
                let text = format!(
                    "{} {} {} roku",
                    ordinal(day, Ordinal::MasculineGenitive),
                    pick(&MONTHS_GENITIVE, month - 1),
                    ordinal(year, Ordinal::MasculineGenitive)
                );
                self.say(&text);
                return end;
            }
        }
        // a clock time: 14:30
        if run.len() <= 2
            && self.mark(at + 1) == Some(':')
            && self.digits(at + 2).is_some_and(|m| m.len() == 2)
        {
            let hour: u64 = run.parse().unwrap_or(0);
            let minutes = self.digits(at + 2).unwrap_or("00").to_owned();
            if hour <= 24 && minutes.as_str() < "60" {
                let case = if self.recently(&OBLIQUE_HOUR_CUES, 1) {
                    Ordinal::FeminineOblique
                } else {
                    Ordinal::FeminineNominative
                };
                let mut text = ordinal(hour, case);
                if minutes != "00" {
                    text.push(' ');
                    text.push_str(&digits_read(&minutes));
                }
                self.say(&text);
                return at + 3;
            }
        }
        // a decimal: 12,5
        if self.mark(at + 1) == Some(',') && self.digits(at + 2).is_some() {
            let fraction = self.digits(at + 2).unwrap_or("0").to_owned();
            let text = format!("{} przecinek {}", digits_read(run), digits_read(&fraction));
            self.say(&text);
            return self.unit_after(at + 3, None);
        }
        // spaced thousands: 1 234 567
        let (value, end) = match self.spaced(at) {
            Some(spaced) => spaced,
            None => match run.parse::<u64>() {
                Ok(n) if !(run.len() > 1 && run.starts_with('0')) => (n, at + 1),
                _ => {
                    let text = digits_read(run);
                    self.say(&text);
                    return at + 1;
                }
            },
        };
        // a day before a month's genitive
        if let Some((word, _)) = self.next_word(end)
            && (1..=31).contains(&value)
            && MONTHS_GENITIVE.contains(&word.as_str())
        {
            let text = ordinal(value, Ordinal::MasculineGenitive);
            self.say(&text);
            return end;
        }
        // a year before `roku` or `r.`
        if let Some((word, after)) = self.next_word(end)
            && (1000..=2999).contains(&value)
            && (word == "roku" || word == "r" && self.mark(after) == Some('.'))
        {
            let case = if self.said.last().is_some_and(|w| w == "w") {
                Ordinal::MasculineLocative
            } else {
                Ordinal::MasculineGenitive
            };
            let text = format!("{} roku", ordinal(value, case));
            self.say(&text);
            return if word == "r" { after + 1 } else { after };
        }
        let text = cardinal(value);
        self.say(&text);
        self.unit_after(end, Some(value))
    }
}

/// **Polish text spelled out for speech.**
#[must_use]
pub fn polish(text: &str) -> String {
    Reader {
        pieces: pieces(text),
        out: String::with_capacity(text.len() * 2),
        said: Vec::new(),
    }
    .read()
}

#[cfg(test)]
mod tests {
    use super::{Ordinal, cardinal, ordinal, polish};

    #[test]
    fn cardinals_agree_with_their_scales() {
        assert_eq!(cardinal(0), "zero");
        assert_eq!(
            cardinal(1_234_567),
            "milion dwieście trzydzieści cztery tysiące pięćset sześćdziesiąt siedem"
        );
        assert_eq!(cardinal(2026), "dwa tysiące dwadzieścia sześć");
        assert_eq!(cardinal(12_000), "dwanaście tysięcy");
        assert_eq!(cardinal(22_000), "dwadzieścia dwa tysiące");
        assert_eq!(cardinal(5_000_000), "pięć milionów");
        assert_eq!(cardinal(1000), "tysiąc");
        assert_eq!(cardinal(115), "sto piętnaście");
    }

    #[test]
    fn ordinals_inflect_their_last_words() {
        assert_eq!(
            ordinal(2026, Ordinal::MasculineGenitive),
            "dwa tysiące dwudziestego szóstego"
        );
        assert_eq!(
            ordinal(2026, Ordinal::MasculineLocative),
            "dwa tysiące dwudziestym szóstym"
        );
        assert_eq!(ordinal(2000, Ordinal::MasculineGenitive), "dwutysięcznego");
        assert_eq!(
            ordinal(1900, Ordinal::MasculineGenitive),
            "tysiąc dziewięćsetnego"
        );
        assert_eq!(ordinal(3, Ordinal::FeminineNominative), "trzecia");
        assert_eq!(ordinal(2, Ordinal::FeminineNominative), "druga");
        assert_eq!(ordinal(22, Ordinal::FeminineOblique), "dwudziestej drugiej");
        assert_eq!(ordinal(3, Ordinal::MasculineGenitive), "trzeciego");
    }

    #[test]
    fn the_dump_sentences_read_as_words() {
        assert_eq!(
            polish(
                "W 2026 roku sprzedaliśmy 1 234 567 egzemplarzy, czyli o 12,5 procent więcej niż rok wcześniej."
            ),
            "W dwa tysiące dwudziestym szóstym roku sprzedaliśmy milion dwieście trzydzieści cztery tysiące pięćset \
             sześćdziesiąt siedem egzemplarzy, czyli o dwanaście przecinek pięć procent więcej niż rok wcześniej."
        );
        assert_eq!(
            polish(
                "Spotkanie odbędzie się 17 grudnia 2026 roku o godzinie 14:30, a następne 3 stycznia."
            ),
            "Spotkanie odbędzie się siedemnastego grudnia dwa tysiące dwudziestego szóstego roku o godzinie czternastej \
             trzydzieści, a następne trzeciego stycznia."
        );
        assert_eq!(
            polish(
                "Proszę zadzwonić pod numer 601 234 567 albo napisać na adres ulica Długa 12 w Gdańsku."
            ),
            "Proszę zadzwonić pod numer sześćset jeden, dwieście trzydzieści cztery, pięćset sześćdziesiąt siedem albo \
             napisać na adres ulica Długa dwanaście w Gdańsku."
        );
    }

    #[test]
    fn units_abbreviations_and_dates() {
        assert_eq!(polish("Kosztuje 5 zł."), "Kosztuje pięć złotych.");
        assert_eq!(
            polish("Kosztuje 22 zł, a nie 1 zł."),
            "Kosztuje dwadzieścia dwa złote, a nie jeden złoty."
        );
        assert_eq!(
            polish("Było 2,5 km i 30%."),
            "Było dwa przecinek pięć kilometra i trzydzieści procent."
        );
        assert_eq!(
            polish("Np. jabłka, gruszki itd."),
            "Na przykład jabłka, gruszki i tak dalej."
        );
        assert_eq!(
            polish("Adres: ul. Długa 12, m.in. dla gości."),
            "Adres: ulica Długa dwanaście, między innymi dla gości."
        );
        assert_eq!(
            polish("Dnia 17.12.2026 r. zaczynamy."),
            "Dnia siedemnastego grudnia dwa tysiące dwudziestego szóstego roku zaczynamy."
        );
        assert_eq!(
            polish("Tel. +48 601-234-567"),
            "Telefon plus czterdzieści osiem, sześćset jeden, dwieście trzydzieści cztery, pięćset sześćdziesiąt siedem"
        );
        assert_eq!(polish("Jest 7:05."), "Jest siódma zero pięć.");
        assert_eq!(polish("Było -3 °C."), "Było minus trzy stopnie Celsjusza.");
        assert_eq!(polish("Zażółć gęślą jaźń."), "Zażółć gęślą jaźń.");
    }
}
