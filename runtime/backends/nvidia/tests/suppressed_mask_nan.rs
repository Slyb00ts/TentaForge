// =============================================================================
// File: suppressed_mask_nan.rs
// Description: The head mask (`dflash_mask_words_f32`, a model's suppressed words and the words a draft never proposes)
//              writes negative infinity at each listed word of a head window that is not a NaN and keeps a NaN where it
//              stands, so a row holding one names no token on every road. Hardware, run by hand.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test suppressed_mask_nan -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use tenta_backend_nvidia::driver::{Arg, Driver};
use tenta_backend_nvidia::emitter::kernels::dflash as dk;
use tenta_backend_nvidia::kernel::Target;
use tenta_device::plugin::repr::{GreedyPickRepr, SuppressedTokensRepr};

const WINDOW: usize = 4_096;
const FROM: u32 = 1_000;

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// **A listed NaN stays a NaN** (the review of b2ccfeac1, its High 2). Five rows of a window `FROM .. FROM + WINDOW`:
/// numbers whose peak is a listed word; numbers whose listed first word of the window holds a NaN (`[NaN, 5.0, ...]`);
/// NaN alone; negative infinity but at listed words; NaN but at listed words. The list names words below, inside and
/// past the window. Every row is the host's mask bit for bit (a listed word that is not a NaN negative infinity, a NaN
/// kept, as on the Apple GPU and the CPU, so a sampled pick refuses a row holding one on every road), and each row's
/// greedy pick is the host's `of_row`: the first row a word the list leaves alone, the row of nothing but NaN no token,
/// and the row of NaN but at listed words, now negative infinity there, the first such word (window word 0) beside no
/// candidate and a value of negative infinity, as the definition answers `[NaN, -inf, -inf]`. The host reads a pick with
/// no candidate as no token (`TokenSelection::of`, the verify walk, a chained round's `ChainPick::token`), so a listed
/// word is never served.
///
/// **Mutation.** Drop the kernel's NaN test (store unconditionally): the second row loses its NaN and the row of nothing
/// but NaN answers a listed word at negative infinity in place of no token.
#[test]
#[ignore = "opens card 0"]
fn a_listed_nan_stays_and_a_masked_row_has_no_candidate() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = Target::of_capability(card.info().compute_capability).expect("a target");
    let kernel = dk::dflash_mask_words_f32(target).expect("the kernel is emitted");
    let module = card.load_ptx(kernel.image.text()).expect("the module");
    let function = module
        .function(&kernel.descriptor.name)
        .expect("the function");
    // word FROM - 1 lies below the window, FROM + WINDOW past it
    let mut list: Vec<u32> = vec![FROM - 1, FROM, FROM + 7];
    list.extend((0..40_u32).map(|word| FROM + 100 + word * 97));
    list.push(FROM + WINDOW as u32);
    let inside = |word: u32| (FROM..FROM + WINDOW as u32).contains(&word);
    let mut rows = vec![vec![0.0_f32; WINDOW]; 5];
    for (at, value) in rows[0].iter_mut().enumerate() {
        *value = ((at * 7_919) % 1_000) as f32 / 100.0 - 5.0;
    }
    rows[0][7] = 99.0;
    rows[1].fill(5.0);
    rows[1][0] = f32::NAN;
    rows[2].fill(f32::NAN);
    rows[3].fill(f32::NEG_INFINITY);
    rows[4].fill(f32::NAN);
    for word in list.iter().copied().filter(|word| inside(*word)) {
        rows[3][(word - FROM) as usize] = 5.0;
        rows[4][(word - FROM) as usize] = 5.0;
    }
    let in_window: Vec<u32> = list
        .iter()
        .copied()
        .filter(|word| inside(*word))
        .map(|word| word - FROM)
        .collect();
    let mut masked = rows.clone();
    for values in &mut masked {
        SuppressedTokensRepr::mask_row(&in_window, values);
    }
    let logits = card.alloc(rows.len() * WINDOW * 4).expect("the rows");
    logits.write(&floats(&rows.concat())).expect("written");
    let words = card.alloc(list.len() * 4).expect("the list");
    let listed: Vec<u8> = list.iter().flat_map(|word| word.to_le_bytes()).collect();
    words.write(&listed).expect("written");
    function
        .launch(
            [rows.len() as u32, 1, 1],
            [32, 1, 1],
            0,
            &[
                Arg::Ptr(&logits),
                Arg::Ptr(&words),
                Arg::U32(list.len() as u32),
                Arg::U32(FROM),
                Arg::U32(WINDOW as u32),
            ],
            None,
        )
        .expect("the launch");
    card.synchronize().expect("the card");
    let mut answered = vec![0_u8; rows.len() * WINDOW * 4];
    logits.read(&mut answered).expect("read");
    for (row, values) in masked.iter().enumerate() {
        let got: Vec<f32> = answered[row * WINDOW * 4..(row + 1) * WINDOW * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        let differing = got
            .iter()
            .zip(values)
            .filter(|(got, want)| got.to_bits() != want.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "row {row}: elements differing from the host's mask"
        );
        let pick = GreedyPickRepr::of_row(&got);
        println!("mask-nan row={row} pick={pick:?}");
        assert_eq!(pick, GreedyPickRepr::of_row(values), "row {row}");
    }
    let first = GreedyPickRepr::of_row(&masked[0]).token;
    assert!(!list.contains(&(first + FROM)), "a listed word picked");
    assert!(masked[1][0].is_nan(), "the listed NaN stays");
    assert_eq!(
        GreedyPickRepr::of_row(&masked[2]).token,
        GreedyPickRepr::NONE_TOKEN,
        "the row of nothing but NaN names no token"
    );
    let listed_only = GreedyPickRepr::of_row(&masked[4]);
    assert_eq!(
        (listed_only.token, listed_only.candidates, listed_only.value),
        (0, 0, f32::NEG_INFINITY.to_bits()),
        "the row of NaN but at listed words: the first masked word, no candidate"
    );
}
