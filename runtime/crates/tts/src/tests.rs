use crate::config::PiperConfig;
use crate::noise::SeededNormals;
use crate::plan::{frame_tokens, widths};
use crate::wav::encode_pcm16;

const CONFIG: &str = r#"{"audio":{"sample_rate":16000},"espeak":{"voice":"en-us"},
"inference":{"noise_scale":0.667,"length_scale":1,"noise_w":0.8},"num_symbols":256,"num_speakers":1,
"phoneme_id_map":{"_":[0],"^":[1],"$":[2]," ":[3],"h":[20],"ə":[59]}}"#;

#[test]
fn a_phoneme_string_becomes_bos_pairs_eos() {
    let config = PiperConfig::parse(CONFIG).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(config.sample_rate, 16_000);
    assert_eq!(config.espeak_voice, "en-us");
    assert_eq!(
        config.ids("h\u{259} h").unwrap_or_default(),
        vec![1, 20, 0, 59, 0, 3, 0, 20, 0, 2]
    );
    assert!(config.ids("z").is_err());
}

#[test]
fn durations_round_up_and_expand_to_frame_tokens() {
    let w = widths(&[0.0, 0.5_f32.ln(), (2.5_f32).ln()], 1.0, 256);
    assert_eq!(w, vec![1, 1, 3]);
    // the clamp is on the integer count: 3 frames, bounded at 2
    assert_eq!(
        widths(&[0.0, 0.5_f32.ln(), (2.5_f32).ln()], 1.0, 2),
        vec![1, 1, 2]
    );
    assert_eq!(frame_tokens(&w), vec![0, 1, 2, 2, 2]);
    assert_eq!(frame_tokens(&[0, 0]), vec![0]);
}

#[test]
fn the_same_seed_draws_the_same_normals() {
    let a = SeededNormals::new(7).take(64);
    let b = SeededNormals::new(7).take(64);
    assert_eq!(a, b);
    let mean = a.iter().sum::<f32>() / 64.0;
    assert!(mean.abs() < 0.5);
    assert_ne!(a, SeededNormals::new(8).take(64));
}

#[test]
fn a_wave_file_has_its_header_and_clipped_samples() {
    let bytes = encode_pcm16(&[0.0, 1.5, -1.5], 16_000);
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(bytes.len(), 44 + 6);
    assert_eq!(i16::from_le_bytes([bytes[46], bytes[47]]), 32_767);
    assert_eq!(i16::from_le_bytes([bytes[48], bytes[49]]), -32_767);
}

#[test]
fn english_words_come_from_the_dictionary() {
    let english = crate::english::EnglishPhonemizer::from_dictionary(
        "hello HH AH0 L OW1\nworld W ER1 L D\nthe DH AH0\n",
    );
    assert_eq!(english.phonemize("Hello, world."), "həlˈoʊ, wˈɜːld.");
    assert_eq!(english.phonemize("the world"), "ðə wˈɜːld");
}

#[test]
fn english_reads_numbers_and_spells_unknown_words() {
    let english = crate::english::EnglishPhonemizer::from_dictionary("one W AH1 N\n");
    assert_eq!(english.phonemize("1"), "wˈʌn");
    assert!(!english.phonemize("zzyx").is_empty());
}

#[test]
fn polish_follows_its_spelling_rules() {
    let polish = crate::polish::PolishPhonemizer;
    assert_eq!(
        polish.phonemize("Dzień dobry, jak się masz?"),
        "dʑˈɛɲ dˈɔbrɨ, jˈak ɕɛ mˈaʃ?"
    );
    // Final devoicing, the nasal vowel before a stop, and `w` copying the voicing of the next word.
    assert_eq!(polish.phonemize("ogród"), "ˈɔɡrut");
    assert_eq!(polish.phonemize("w trzcinie"), "f tʃtɕˈiɲʲɛ");
}

#[test]
fn german_follows_its_spelling_rules() {
    let german = crate::german::GermanPhonemizer;
    // Vowel length from the consonants after it, the ach- and ich-sounds, and `sp` at a stem start.
    assert_eq!(
        german.phonemize("Guten Tag, wie geht es Ihnen heute?"),
        "ɡˈuːtən tˈɑːk, viː ɡˈeːt ɛs ˌiːnən hˈɔøtə?"
    );
    assert_eq!(
        german.phonemize("Das Wetter ist sehr schön."),
        "das vˈɛtɜ ɪst zˈeːɾ ʃˈøːn."
    );
    assert_eq!(
        german.phonemize("Die Kinder spielen im Garten."),
        "diː kˈɪndɜ ʃpˈiːlən ɪm ɡˈaɾtən."
    );
    // Final devoicing and an unstressed prefix.
    assert_eq!(german.phonemize("Der Hund"), "dɛɾ hˈʊnt");
    assert_eq!(german.phonemize("gemacht"), "ɡəmˈaxt");
}

#[test]
fn counter_based_normals_are_keyed_by_seed_stream_and_element() {
    use crate::noise::{normal, normals, philox4x32_10};
    // The published known answers of Philox-4x32-10 (Random123's kat_vectors).
    assert_eq!(
        philox4x32_10([0, 0, 0, 0], [0, 0]),
        [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
    );
    assert_eq!(
        philox4x32_10([0xffff_ffff; 4], [0xffff_ffff; 2]),
        [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
    );
    // Element e does not depend on how many were asked for, nor on the order.
    let all = normals(7, 0, 64);
    assert_eq!(all[37], normal(7, 0, 37));
    assert_eq!(all[..10], normals(7, 0, 10)[..]);
    assert_ne!(normals(7, 0, 8), normals(7, 1, 8));
    assert_ne!(normals(7, 0, 8), normals(8, 0, 8));
    let mean = all.iter().sum::<f32>() / 64.0;
    assert!(mean.abs() < 0.5);
}
