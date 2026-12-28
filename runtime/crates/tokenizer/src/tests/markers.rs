// =============================================================================
// File: markers.rs
// Description: The search for special spellings held against its plain definition, on every kind of vocabulary.
// Example: cargo test -p tenta-tokenizer markers; the files' own vocabularies: cargo test -p tenta-tokenizer markers -- --ignored
// =============================================================================

//! **The definition**: for each special spelling, longest first and by id on a tie, every place it stands in what is
//! left of the text, from the left, a client's byte never touched where the text is a prompt. The product reads a text
//! once for all spellings and only where a marker may stand; here each spelling reads all of it, byte by byte.

use super::{Builder, CONTROL, USER_DEFINED};
use crate::source::VocabularyLimits;
use crate::tokenizer::{
    Fragment, MarkerGate, PromptText, Tokenizer, TokenizerConstruction,
    TokenizerConstructionPurpose, TokenizerOpenInput,
};
use crate::vocabulary::WALKED_BYTES;
use tenta_model_formats::{GgufLimits, read_release_tokenizer};

/// Whether a marker spelled at `start..end` is the marker under `gate`: under a prompt's, only where it touches no
/// client range.
fn admits(gate: MarkerGate<'_>, gated: bool, start: usize, end: usize) -> bool {
    match gate {
        MarkerGate::Everywhere => true,
        MarkerGate::Nowhere => !gated,
        MarkerGate::OutsideOf(client) => client
            .iter()
            .all(|range| range.end <= start || range.start >= end),
    }
}

/// The definition's pieces of `text`, `cuts` between them.
fn defined(
    tokenizer: &Tokenizer,
    text: &[u8],
    gate: MarkerGate<'_>,
    cuts: &[usize],
) -> Vec<Fragment> {
    let vocabulary = tokenizer.vocabulary();
    // the piece each byte belongs to: a text's number, or a marker's token and start
    let mut taken: Vec<Option<(u32, usize)>> = vec![None; text.len()];
    for special in vocabulary.specials_longest_first() {
        let marker = vocabulary.token_spelling(*special).expect("a spelling");
        let gated = vocabulary.is_parse_special_gated(*special);
        for start in 0..(text.len() + 1).saturating_sub(marker.len()) {
            let end = start + marker.len();
            if text[start..end] == *marker
                && taken[start..end].iter().all(Option::is_none)
                && !cuts.iter().any(|cut| start < *cut && *cut < end)
                && admits(gate, gated, start, end)
            {
                taken[start..end].fill(Some((*special, start)));
            }
        }
    }
    let mut pieces = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let mut end = start + 1;
        while end < text.len()
            && taken[end] == taken[start]
            && (taken[start].is_some() || !cuts.contains(&end))
        {
            end += 1;
        }
        pieces.push(match taken[start] {
            Some((special, _)) => Fragment::Marker(special),
            None => Fragment::Text {
                start,
                length: end - start,
            },
        });
        start = end;
    }
    pieces
}

fn same(tokenizer: &Tokenizer, prompt: &PromptText) {
    let (text, cuts) = (prompt.as_str().as_bytes(), prompt.cuts());
    for gate in [
        MarkerGate::OutsideOf(prompt.content_ranges()),
        MarkerGate::Everywhere,
        MarkerGate::Nowhere,
    ] {
        assert_eq!(
            tokenizer.partition(text, gate, cuts).expect("the pieces"),
            defined(tokenizer, text, gate, cuts),
            "{gate:?} of {prompt:?}"
        );
    }
}

/// A xorshift draw from a fixed seed, so a failure is the same in every run.
struct Draws(u64);

impl Draws {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit as u64) as usize
    }
}

/// `prompts` prompts of whole spellings, halves, doubled ones and text, each part a client's or the template's, some
/// cut; then the borders a chat has.
fn random_and_bordered(tokenizer: &Tokenizer, prompts: usize) {
    let vocabulary = tokenizer.vocabulary();
    let spellings: Vec<&str> = vocabulary
        .specials_longest_first()
        .iter()
        .filter_map(|special| std::str::from_utf8(vocabulary.token_spelling(*special).ok()?).ok())
        .collect();
    let half = |spelling: &str| {
        (spelling.len() / 2..spelling.len())
            .find(|at| spelling.is_char_boundary(*at))
            .unwrap_or(0)
    };
    let mut draws = Draws(0x9E37_79B9_7F4A_7C15);
    for _ in 0..prompts {
        let mut prompt = PromptText::new();
        for _ in 0..=draws.below(9) {
            let spelling = spellings[draws.below(spellings.len())];
            let middle = half(spelling);
            let part = match draws.below(8) {
                0 | 1 => spelling.to_owned(),
                2 => spelling[..middle].to_owned(),
                3 => spelling[middle..].to_owned(),
                4 => format!("{spelling}{spelling}{}", &spelling[..middle]),
                5 => format!(" {spelling}\n"),
                6 => "\n\n  \n".to_owned(),
                _ => "a word <b".to_owned(),
            };
            if draws.below(2) == 0 {
                prompt.push_markup(&part);
            } else {
                prompt.push_content(&part);
            }
            if draws.below(5) == 0 {
                prompt.push_cut();
            }
        }
        same(tokenizer, &prompt);
    }
    for spelling in spellings
        .iter()
        .take(40)
        .chain(spellings.iter().rev().take(40))
    {
        let (left, right) = spelling.split_at(half(spelling));
        let content = |text: &str| (true, text.to_owned());
        let markup = |text: &str| (false, text.to_owned());
        for parts in [
            vec![markup(left), content(right)],
            vec![content(left), markup(right)],
            // no content between two halves the template wrote: one marker
            vec![markup(left), content(""), markup(right)],
            vec![markup(left), content("x"), markup(right)],
            vec![markup(spelling), content(spelling), markup(spelling)],
            vec![
                markup(&format!("{spelling}\n")),
                content(&format!("\n {spelling}\n")),
                markup(&format!("\n{spelling}")),
            ],
            // a tool's answer of two contents beside each other, and one that spells the turn's end
            vec![
                markup(spelling),
                content(left),
                content(right),
                markup(spelling),
                content(&format!("{{\"a\": \"{spelling}\"}}")),
                markup(spelling),
            ],
            vec![content(spelling)],
            vec![content("")],
        ] {
            for cut in 0..=parts.len() {
                let mut prompt = PromptText::new();
                for (at, (client, text)) in parts.iter().enumerate() {
                    if at == cut {
                        prompt.push_cut();
                    }
                    if *client {
                        prompt.push_content(text);
                    } else {
                        prompt.push_markup(text);
                    }
                }
                same(tokenizer, &prompt);
            }
        }
    }
}

/// Spellings that contain, begin and overlap one another, of both kinds, as the families' vocabularies hold them.
fn with_markers(mut builder: Builder) -> Builder {
    for (spelling, kind) in [
        ("<s>", CONTROL),
        ("<|im|>", CONTROL),
        ("<|im_start|>", CONTROL),
        ("<|im_end|>", CONTROL),
        ("|im", USER_DEFINED),
        ("[INST]", CONTROL),
        ("[/INST]", CONTROL),
        ("[IMG]", CONTROL),
        ("[IMG_BREAK]", CONTROL),
        ("<|turn>", USER_DEFINED),
        ("<turn|>", USER_DEFINED),
        ("<|tool_response>", USER_DEFINED),
        ("<think>", USER_DEFINED),
        ("</think>", USER_DEFINED),
        ("\n", USER_DEFINED),
        ("\n\n", USER_DEFINED),
        ("\n\n\n", USER_DEFINED),
        ("  ", USER_DEFINED),
        ("abab", USER_DEFINED),
        ("ab", CONTROL),
        ("żółw", USER_DEFINED),
        ("ż", CONTROL),
    ] {
        builder = builder.token(spelling.as_bytes(), kind, 0.0);
    }
    // one byte under, at and over what the pass over a text looks for
    for length in WALKED_BYTES - 1..=WALKED_BYTES + 1 {
        let spelling = format!("<|{}|>", "long".repeat(20)[..length - 4].to_owned());
        builder = builder.token(spelling.as_bytes(), CONTROL, 0.0);
    }
    builder = builder.token("ab".repeat(WALKED_BYTES).as_bytes(), USER_DEFINED, 0.0);
    for number in 0..200 {
        builder = builder.token(format!("<SPECIAL_{number}>").as_bytes(), CONTROL, 0.0);
    }
    builder
}

/// **Every algorithm's vocabulary answers the definition's pieces**, under a prompt's gate, with markers read
/// everywhere, and with none read but those the model's own tooling splits out.
///
/// Mutation caught: a stretch that begins at a client range's start instead of its end; a prompt's search that reads
/// the client's text; a pass that forgets a spelling another one begins with.
#[test]
fn the_search_for_markers_answers_its_definition() {
    let builders = [
        Builder::sentence_piece().text("a", -1.0),
        Builder::gemma4().text("a", -1.0),
        Builder::byte_level(),
        Builder::byte_level().model("gpt2", "tekken-num3"),
    ];
    for builder in builders {
        let original = with_markers(builder).build();
        let tokenizer = original
            .tokenizer()
            .unwrap_or_else(|| panic!("a vocabulary: {:?}", original.refusal()));
        random_and_bordered(tokenizer, 1000);
    }
}

/// **A spelling longer than the pass looks for is found by its own search**: the marker where the template wrote it, text
/// where a client did, and split out of no text that asks for none.
///
/// Mutation caught: leaving the long spellings out of the answer with the pass.
#[test]
fn a_spelling_longer_than_the_pass_looks_for_is_still_a_marker() {
    let long = format!("<{}>", "x".repeat(WALKED_BYTES));
    let original = Builder::byte_level()
        .byte_alphabet()
        .token(long.as_bytes(), CONTROL, 0.0)
        .build();
    let tokenizer = original.tokenizer().expect("a vocabulary");
    let marker = tokenizer.vocabulary().specials_longest_first()[0];
    let mut prompt = PromptText::markup(&long);
    prompt.push_content(&long);
    let (text, whole) = (prompt.as_str().as_bytes(), long.len());
    let pieces = |gate| tokenizer.partition(text, gate, &[]).expect("the pieces");
    let content = Fragment::Text {
        start: whole,
        length: whole,
    };
    assert_eq!(
        pieces(MarkerGate::OutsideOf(prompt.content_ranges())),
        [Fragment::Marker(marker), content]
    );
    assert_eq!(
        pieces(MarkerGate::Everywhere),
        [Fragment::Marker(marker); 2]
    );
    let text = Fragment::Text {
        start: 0,
        length: 2 * whole,
    };
    assert_eq!(pieces(MarkerGate::Nowhere), [text]);
}

/// **A text costs a bounded number of steps a byte, whatever the file spells**: the longest run of one byte a pass walks
/// is [`WALKED_BYTES`], though the file's spelling of that byte is 4,096 long, and a text that asks for no control
/// spelling walks none. Counted in steps, not in time.
///
/// Mutation caught: an index without the bound (4,095 steps a byte); one index for both kinds of caller.
#[test]
fn a_text_costs_a_bounded_number_of_steps_a_byte() {
    let mut builder = Builder::byte_level().byte_alphabet();
    for length in [4096, WALKED_BYTES + 1, WALKED_BYTES] {
        builder = builder.token("a".repeat(length).as_bytes(), CONTROL, 0.0);
    }
    let original = builder.build();
    let vocabulary = original.tokenizer().expect("a vocabulary").vocabulary();
    let text = vec![b'a'; 64 * 1024];
    let steps = |asked| {
        let mut steps = 0;
        let whole = std::iter::once(0..text.len());
        let standing = vocabulary.specials_standing_in(&text, whole, asked, || steps += 1);
        (steps, standing.len())
    };
    let (asked, standing) = steps(true);
    assert!(
        asked > text.len() && asked < text.len() * WALKED_BYTES,
        "{asked} steps over {} bytes",
        text.len()
    );
    assert_eq!(standing, 3);
    assert_eq!(steps(false), (0, 0));
}

/// The same on each served family's own vocabulary, over random prompts and over the suite's own corpora, whose every
/// third stretch is a client's.
#[test]
#[ignore = "reads the vocabularies of model files in the test-models directory"]
fn the_files_vocabularies_answer_the_definition() {
    let limits = || TokenizerConstructionPurpose::Tokenizer {
        vocabulary_limits: VocabularyLimits::default(),
    };
    let check = |name: &str, tokenizer: &Tokenizer| {
        let specials = tokenizer.vocabulary().specials_longest_first().len();
        random_and_bordered(tokenizer, 100);
        for corpus in [
            include_str!("../../tests/fixtures/gemma4-e2b-chat-corpus-v1.tsv"),
            include_str!("../../tests/fixtures/muse-glimmer-tokenizer-v1.json"),
            include_str!("../../tests/fixtures/qwen4-tiktoken-v1.json"),
            include_str!("../../tests/fixtures/tekken-num3.jsonl"),
        ] {
            let mut prompt = PromptText::new();
            for (at, line) in corpus
                .chars()
                .take(6000)
                .collect::<Vec<_>>()
                .chunks(97)
                .enumerate()
            {
                let line: String = line.iter().collect();
                if at % 3 == 2 {
                    prompt.push_content(&line);
                } else {
                    prompt.push_markup(&line);
                }
            }
            same(tokenizer, &prompt);
        }
        let longest = tokenizer.vocabulary().specials_longest_first()[0];
        let longest = tokenizer
            .vocabulary()
            .token_spelling(longest)
            .map_or(0, <[u8]>::len);
        println!(
            "{name}: {specials} special spellings of at most {longest} bytes, the definition's pieces"
        );
    };
    let mut read = 0;
    for file in [
        "nemochonk/target.gguf",
        "bench/gemma-4-E2B_q4_0-it.gguf",
        "bench/gemma-4-31B_q4_0-it.gguf",
        "bench/bielik-7b-Q4_K_M.gguf",
        "bench/qwen35-0.8b-Q4_K_M.gguf",
        "bench/qwen38-27b-Q4_K_M.gguf",
        "muse-glimmer/gguf/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
    ] {
        let path = std::path::PathBuf::from(tenta_test_models::path(file));
        if !path.exists() {
            println!("{file}: not on this machine, not read");
            continue;
        }
        let mut original = TokenizerConstruction::prepare(
            TokenizerOpenInput::prepare(path, GgufLimits::default()),
            limits(),
        );
        assert!(
            Tokenizer::open_frozen(&mut original),
            "{file}: {:?}",
            original.refusal()
        );
        check(file, original.tokenizer().expect("a tokenizer"));
        read += 1;
    }
    let release = "mlx/Qwen4-35B-A3B-oQ4e-mtp";
    if let Ok(document) =
        read_release_tokenizer(std::path::Path::new(tenta_test_models::path(release)))
    {
        let mut original = TokenizerConstruction::prepare(document, limits());
        assert!(
            Tokenizer::from_admitted_document(&mut original),
            "{release}: {:?}",
            original.refusal()
        );
        check(release, original.tokenizer().expect("a tokenizer"));
        read += 1;
    } else {
        println!("{release}: not on this machine, not read");
    }
    assert!(read > 0, "no vocabulary was read");
}
