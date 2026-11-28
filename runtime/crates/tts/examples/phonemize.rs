// =============================================================================
// File: phonemize.rs
// Description: Reads lines of text on stdin and prints each line's phonemes in the language named by the first argument (en, pl or de), for the comparison tool in evidence/TF-P02-082/phonemizer.
// Example: echo "Hello world." | cargo run -q -p tenta-tts --example phonemize -- en
// =============================================================================
#![allow(clippy::print_stdout)]

use std::io::BufRead;

fn main() {
    let language = std::env::args().nth(1);
    let polish = language.as_deref() == Some("pl");
    let german = language.as_deref() == Some("de");
    let english = tenta_tts::english::EnglishPhonemizer::bundled();
    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        if german {
            println!("{}", tenta_tts::german::GermanPhonemizer.phonemize(&line));
        } else if polish {
            println!("{}", tenta_tts::polish::PolishPhonemizer.phonemize(&line));
        } else {
            println!("{}", english.phonemize(&line));
        }
    }
}
