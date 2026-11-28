// =============================================================================
// File: tests.rs
// Description: Tests of the audio front end: the WAV reader's accept and refuse cases, the resampler against analytic tones, and the log-mel against an independent f64 reference.
// Example: cargo test -p tenta-audio
// =============================================================================

use crate::mel::{HOP, MelBank, N_BINS, N_FFT, Spectrogram, WINDOW_FRAMES};
use crate::resample::{downmix, to_16k};
use crate::wav::{Limits, decode};
use crate::{AudioError, to_16k_mono};

fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    let block = channels * (bits / 8);
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * u32::from(block)).to_le_bytes());
    out.extend_from_slice(&block.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    out
}

fn tone(rate: u32, hertz: f64, seconds: f64) -> Vec<f32> {
    (0..(f64::from(rate) * seconds) as usize)
        .map(|n| (core::f64::consts::TAU * hertz * n as f64 / f64::from(rate)).sin() as f32)
        .collect()
}

/// **The WAV reader returns the samples the file holds, in every supported encoding.**
///
/// **Mutation.** Divide 16-bit samples by 32767, or read 24-bit samples without the sign extension: the exact
/// values fail.
#[test]
fn the_wav_reader_returns_the_samples_of_every_supported_encoding() {
    let limits = Limits::default();
    let pcm16: Vec<u8> = [0_i16, 16_384, -32_768, 32_767]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let got = decode(&wav(1, 1, 16_000, 16, &pcm16), &limits).expect("16-bit PCM");
    assert_eq!(got.samples, vec![0.0, 0.5, -1.0, 32_767.0 / 32_768.0]);
    let pcm8 = [0_u8, 128, 255];
    let got = decode(&wav(1, 1, 16_000, 8, &pcm8), &limits).expect("8-bit PCM");
    assert_eq!(got.samples, vec![-1.0, 0.0, 127.0 / 128.0]);
    let pcm24: Vec<u8> = [0x40_0000_i32, -0x80_0000]
        .iter()
        .flat_map(|v| v.to_le_bytes()[..3].to_vec())
        .collect();
    let got = decode(&wav(1, 1, 16_000, 24, &pcm24), &limits).expect("24-bit PCM");
    assert_eq!(got.samples, vec![0.5, -1.0]);
    let pcm32: Vec<u8> = [i32::MIN, 0x4000_0000]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let got = decode(&wav(1, 1, 16_000, 32, &pcm32), &limits).expect("32-bit PCM");
    assert_eq!(got.samples, vec![-1.0, 0.5]);
    let float32: Vec<u8> = [0.25_f32, f32::NAN, -0.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let got = decode(&wav(3, 1, 16_000, 32, &float32), &limits).expect("float32");
    assert_eq!(got.samples, vec![0.25, 0.0, -0.5], "a NaN is silence");
    let float64: Vec<u8> = [0.125_f64].iter().flat_map(|v| v.to_le_bytes()).collect();
    let got = decode(&wav(3, 1, 16_000, 64, &float64), &limits).expect("float64");
    assert_eq!(got.samples, vec![0.125]);
}

/// **A stereo file down-mixes to the mean of its channels, and the frame count is the samples over the channels.**
#[test]
fn stereo_is_the_mean_of_its_channels() {
    let data: Vec<u8> = [16_384_i16, -16_384, 32_767, 0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let pcm = decode(&wav(1, 2, 16_000, 16, &data), &Limits::default()).expect("stereo");
    assert_eq!((pcm.channels, pcm.samples.len()), (2, 4));
    let mono = downmix(&pcm.samples, 2);
    assert_eq!(mono, vec![0.0, 32_767.0 / 65_536.0]);
}

/// **A file is refused for exactly the bound it breaks, before samples are allocated.**
///
/// **Mutation.** Check the duration after the allocation instead of before it, or compare `>=` where the limit is
/// inclusive: the exact-limit half fails.
#[test]
fn every_bound_refuses_with_its_own_typed_reason() {
    let data = vec![0_u8; 32_000];
    let file = wav(1, 1, 16_000, 16, &data);
    let tight = Limits {
        max_seconds: 1.0,
        ..Limits::default()
    };
    assert!(
        decode(&file, &tight).is_ok(),
        "exactly the limit is allowed"
    );
    let shorter = Limits {
        max_seconds: 0.99,
        ..Limits::default()
    };
    assert_eq!(decode(&file, &shorter), Err(AudioError::TooLong));
    let small = Limits {
        max_bytes: file.len() - 1,
        ..Limits::default()
    };
    assert_eq!(decode(&file, &small), Err(AudioError::TooLarge));
    let mono_only = Limits {
        max_channels: 1,
        ..Limits::default()
    };
    assert_eq!(
        decode(&wav(1, 2, 16_000, 16, &data), &mono_only),
        Err(AudioError::TooManyChannels(2))
    );
    assert_eq!(
        decode(&wav(1, 1, 4_000, 16, &data), &Limits::default()),
        Err(AudioError::SampleRate(4_000))
    );
    assert_eq!(
        decode(&wav(1, 1, 500_000, 16, &data), &Limits::default()),
        Err(AudioError::SampleRate(500_000))
    );
    assert!(matches!(
        decode(&wav(0x55, 1, 16_000, 16, &data), &Limits::default()),
        Err(AudioError::Unsupported(_))
    ));
    assert!(matches!(
        decode(&wav(1, 1, 16_000, 12, &data), &Limits::default()),
        Err(AudioError::Unsupported(_))
    ));
    assert!(matches!(
        decode(&wav(1, 0, 16_000, 16, &data), &Limits::default()),
        Err(AudioError::Unreadable(_))
    ));
    assert!(matches!(
        decode(b"RIFF....WAVX", &Limits::default()),
        Err(AudioError::Unreadable(_))
    ));
    assert!(matches!(
        decode(&[], &Limits::default()),
        Err(AudioError::Unreadable(_))
    ));
    let mut truncated = file.clone();
    truncated.truncate(30);
    assert!(matches!(
        decode(&truncated, &Limits::default()),
        Err(AudioError::Unreadable(_))
    ));
}

/// **A data chunk whose size claims more than the file holds is read to the end; an odd chunk before it is
/// skipped with its pad byte; a trailing partial frame is dropped.**
#[test]
fn unusual_chunk_layouts_are_read() {
    let mut file = wav(1, 1, 16_000, 16, &[1, 0, 2, 0, 3]);
    let size_at = file.len() - 5 - 4;
    file[size_at..size_at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    let got = decode(&file, &Limits::default()).expect("a streamed size");
    assert_eq!(
        got.samples.len(),
        2,
        "two whole frames, the odd byte dropped"
    );
    let mut with_list = Vec::new();
    with_list.extend_from_slice(&wav(1, 1, 16_000, 16, &[])[..36]);
    with_list.extend_from_slice(b"LIST\x03\0\0\0abc\0data\x02\0\0\0\x00\x40");
    let got = decode(&with_list, &Limits::default()).expect("a LIST chunk before data");
    assert_eq!(got.samples, vec![0.5]);
}

/// **Down-sampling a tone gives the tone, to 1e-3 in the interior; a tone above the new Nyquist is gone; DC is kept.**
///
/// The reference is the analytic sine, not a second resampler.
///
/// **Mutation.** Drop the weight normalisation, widen the cutoff to the new Nyquist, or index the phase table by the
/// wrong remainder: the amplitude, the alias or the tone check fails.
#[test]
fn the_resampler_keeps_a_tone_removes_an_alias_and_keeps_dc() {
    for rate in [48_000_u32, 44_100, 22_050, 32_000, 8_000, 96_000, 11_025] {
        let input = tone(rate, 440.0, 1.0);
        let output = to_16k(&input, rate).expect("a served rate");
        assert_eq!(output.len(), 16_000, "{rate}");
        let worst = output
            .iter()
            .enumerate()
            .filter(|(n, _)| (1_000..15_000).contains(n))
            .map(|(n, got)| {
                let want = (core::f64::consts::TAU * 440.0 * n as f64 / 16_000.0).sin();
                (f64::from(*got) - want).abs()
            })
            .fold(0.0, f64::max);
        assert!(worst < 1e-3, "{rate} Hz: worst error {worst}");
    }
    let alias = to_16k(&tone(48_000, 10_000.0, 1.0), 48_000).expect("48 kHz");
    let loudest = alias[1_000..15_000]
        .iter()
        .fold(0.0_f32, |a, v| a.max(v.abs()));
    assert!(
        loudest < 1e-3,
        "a 10 kHz tone at 16 kHz output is above the cutoff: {loudest}"
    );
    let dc = to_16k(&vec![0.5_f32; 48_000], 48_000).expect("48 kHz");
    assert!(dc[500..15_500].iter().all(|v| (v - 0.5).abs() < 1e-6));
    assert_eq!(
        to_16k(&[1.0, 2.0], 16_000).expect("same rate"),
        vec![1.0, 2.0]
    );
    assert_eq!(to_16k(&[1.0], 44_101), Err(AudioError::SampleRate(44_101)));
}

/// The independent reference: a direct O(n^2) DFT in `f64`, the filter bank from the Slaney definition by the
/// piecewise mel formulas written the other way round (hertz edges placed by bisection on the forward map), and the
/// same normalisation rules stated from Whisper's source.
fn reference(samples: &[f32], bins: usize) -> (Vec<f64>, usize) {
    let frames = samples.len() / HOP;
    let pad = N_FFT / 2;
    let at = |i: i64| -> f64 {
        let last = samples.len() as i64 - 1;
        let j = if i < 0 {
            -i
        } else if i > last {
            2 * last - i
        } else {
            i
        };
        f64::from(samples[j as usize])
    };
    let forward = |hz: f64| -> f64 {
        if hz < 1000.0 {
            3.0 * hz / 200.0
        } else {
            15.0 + 27.0 * (hz / 1000.0).ln() / 6.4_f64.ln()
        }
    };
    let invert = |mel: f64| -> f64 {
        let (mut lo, mut hi) = (0.0_f64, 8_000.0_f64);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if forward(mid) < mel {
                lo = mid
            } else {
                hi = mid
            }
        }
        0.5 * (lo + hi)
    };
    let top = forward(8_000.0);
    let edges: Vec<f64> = (0..bins + 2)
        .map(|i| invert(top * i as f64 / (bins + 1) as f64))
        .collect();
    let mut power = vec![0.0_f64; frames * N_BINS];
    for t in 0..frames {
        let frame: Vec<f64> = (0..N_FFT)
            .map(|n| {
                let hann =
                    0.5 * (1.0 - (2.0 * core::f64::consts::PI * n as f64 / N_FFT as f64).cos());
                at((t * HOP + n) as i64 - pad as i64) * hann
            })
            .collect();
        for k in 0..N_BINS {
            let (mut re, mut im) = (0.0, 0.0);
            for (n, x) in frame.iter().enumerate() {
                let angle = 2.0 * core::f64::consts::PI * (k * n % N_FFT) as f64 / N_FFT as f64;
                re += x * angle.cos();
                im -= x * angle.sin();
            }
            power[t * N_BINS + k] = re * re + im * im;
        }
    }
    let mut log = vec![0.0_f64; bins * frames];
    for b in 0..bins {
        let (lo, mid, hi) = (edges[b], edges[b + 1], edges[b + 2]);
        for t in 0..frames {
            let mut sum = 0.0;
            for k in 0..N_BINS {
                let f = k as f64 * 16_000.0 / N_FFT as f64;
                let weight =
                    ((f - lo) / (mid - lo)).min((hi - f) / (hi - mid)).max(0.0) * 2.0 / (hi - lo);
                sum += weight * power[t * N_BINS + k];
            }
            log[b * frames + t] = sum.max(1e-10).log10();
        }
    }
    let highest = log.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for v in &mut log {
        *v = (v.max(highest - 8.0) + 4.0) / 4.0;
    }
    (log, frames)
}

/// **The log-mel equals an independent `f64` reference to 2e-5 on a chirp plus noise, for 80 and 128 bins.**
///
/// The reference shares no code with [`Spectrogram::compute`]: a direct DFT, the mel edges found by bisection on the
/// forward Slaney map, and its own reflection, window and normalisation.
///
/// **Mutation.** Make the window symmetric instead of periodic, drop the reflect padding, take the maximum per frame
/// instead of over the input, or keep the last frame: the tolerance fails.
#[test]
fn the_log_mel_matches_an_independent_f64_reference() {
    let samples: Vec<f32> = (0..16_000_u32)
        .map(|n| {
            let t = f64::from(n) / 16_000.0;
            let chirp = (core::f64::consts::TAU * (200.0 * t + 1_800.0 * t * t)).sin();
            let noise = f64::from((n.wrapping_mul(2_654_435_761) >> 8) % 2_000) / 20_000.0 - 0.05;
            (0.6 * chirp + noise) as f32
        })
        .collect();
    for bins in [80_usize, 128] {
        let bank = MelBank::new(bins).expect("a bank");
        let got = Spectrogram::compute(&bank, &samples);
        let (want, frames) = reference(&samples, bins);
        assert_eq!((got.bins, got.frames), (bins, frames));
        assert_eq!(frames, 100);
        let worst = got
            .values
            .iter()
            .zip(&want)
            .map(|(g, w)| (f64::from(*g) - w).abs())
            .fold(0.0, f64::max);
        assert!(worst < 2e-5, "{bins} bins: worst difference {worst}");
    }
}

/// **Silence is the floor: every value is (log10(1e-10) + 4) / 4 = -1.5, and a pure tone peaks in the bin whose filter holds it.**
#[test]
fn silence_is_the_floor_and_a_tone_lands_in_its_filter() {
    let bank = MelBank::new(80).expect("a bank");
    let silent = Spectrogram::compute(&bank, &vec![0.0; 3_200]);
    assert!(silent.values.iter().all(|v| *v == -1.5));
    let sine = Spectrogram::compute(&bank, &tone(16_000, 1_000.0, 1.0));
    let loudest = (0..80)
        .max_by(|a, b| {
            sine.values[a * sine.frames + 50].total_cmp(&sine.values[b * sine.frames + 50])
        })
        .expect("a bin");
    // 1 kHz is mel 15 of 45.245 over 81 steps: filter centre 26.8, so bins 26 and 27 hold it.
    assert!((26..=27).contains(&loudest), "loudest filter {loudest}");
}

/// **A window is 3000 frames of the spectrogram from `start`, zero past the end.**
#[test]
fn a_window_is_cut_from_the_whole_spectrogram_and_padded_with_zero() {
    let bank = MelBank::new(80).expect("a bank");
    let whole = Spectrogram::compute(&bank, &tone(16_000, 300.0, 2.0));
    assert_eq!(whole.frames, 200);
    let window = whole.window(150);
    assert_eq!(window.len(), 80 * WINDOW_FRAMES);
    assert_eq!(window[0], whole.values[150]);
    assert_eq!(window[49], whole.values[199]);
    assert!(window[50..WINDOW_FRAMES].iter().all(|v| *v == 0.0));
    assert_eq!(window[WINDOW_FRAMES], whole.values[200 + 150]);
    assert!(whole.window(10_000).iter().all(|v| *v == 0.0));
}

/// **The whole path: a 44.1 kHz stereo upload comes out as 16 kHz mono whose log-mel peaks where the tone is.**
#[test]
fn an_upload_goes_to_16k_mono() {
    let rate = 44_100_u32;
    let left = tone(rate, 1_000.0, 1.0);
    let data: Vec<u8> = left
        .iter()
        .flat_map(|v| {
            let s = (*v * 20_000.0) as i16;
            [s.to_le_bytes(), s.to_le_bytes()].concat()
        })
        .collect();
    let mono = to_16k_mono(&wav(1, 2, rate, 16, &data), &Limits::default()).expect("an upload");
    assert_eq!(mono.len(), 16_000);
    let peak = mono[2_000..14_000]
        .iter()
        .fold(0.0_f32, |a, v| a.max(v.abs()));
    assert!((peak - 20_000.0 / 32_768.0).abs() < 2e-3, "{peak}");
}

/// **The log-mel equals the original Hugging Face feature extractor's retained outputs** (`evidence/TF-P02-081/
/// hf-reference-readiness-20261008/`): the 11 s JFK clip, 30 s of silence, a 400-sample ramp and a one-sample impulse,
/// each zero-padded to 30 s, 80 bins by 3000 frames.
/// `TENTA_MELREF_DIR=<dir with jfk.wav and the four decompressed .bin files>`; run by hand with `--ignored`.
#[test]
#[ignore = "reads the retained reference outputs; run by hand with TENTA_MELREF_DIR"]
fn the_log_mel_matches_the_retained_hugging_face_outputs() {
    let dir = std::path::PathBuf::from(std::env::var("TENTA_MELREF_DIR").expect("the directory"));
    let bank = MelBank::new(80).expect("a bank");
    let jfk = std::fs::read(dir.join("jfk.wav")).expect("jfk.wav");
    let jfk = to_16k_mono(&jfk, &Limits::default()).expect("jfk decodes");
    let ramp: Vec<f32> = (0..400)
        .map(|i| (-1.0 + 2.0 * f64::from(i) / 399.0) as f32)
        .collect();
    for (name, signal) in [
        ("jfk-11s", jfk),
        ("silence-30s", Vec::new()),
        ("ramp-400", ramp),
        ("impulse-1", vec![1.0_f32]),
    ] {
        let mut padded = signal.clone();
        padded.resize(crate::mel::WINDOW_SAMPLES + signal.len(), 0.0);
        let got = Spectrogram::compute(&bank, &padded).window(0);
        let want: Vec<f32> = std::fs::read(dir.join(format!("{name}.bin")))
            .expect("the reference")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        assert_eq!(got.len(), want.len(), "{name}");
        let worst = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("MELREF {name}: worst absolute difference {worst:e}");
        assert!(worst < 5e-5, "{name}: {worst}");
    }
}

/// **The log-mel output bits are pinned**: an FNV-1a hash of every output value, for 80 and 128 bins over 3 s of noise and
/// a tone followed by 1 s of zeros. Precomputed twiddle tables and band-limited filter sums are the same arithmetic in the
/// same order as the plain transform, so they must not move a bit. The signal and the front end call only the contract
/// functions of `tenta-numerics`, so the hash is the same on x86_64, aarch64 Linux and Apple; a different value anywhere is a finding, not a reason to
/// regenerate it per platform.
///
/// **Mutation.** Sum a filter's band in reverse, or drop the first weight of a band: the hash changes.
#[test]
fn the_log_mel_bits_are_those_of_the_straightforward_transform() {
    for (bins, golden) in [
        (80_usize, 0xed71_73bb_a60e_f375_u64),
        (128, 0x2797_810f_bc91_f269),
    ] {
        let bank = MelBank::new(bins).expect("a bank");
        let mut seed = 7_u64;
        let mut samples: Vec<f32> = (0..16_000 * 3 + 123)
            .map(|i| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (((seed >> 33) as f32 / 2_147_483_648.0) - 0.5) * 0.3
                    + contract_sin(i as f32 * 0.05) * 0.2
            })
            .collect();
        samples.resize(samples.len() + 16_000, 0.0);
        let spectrogram = Spectrogram::compute(&bank, &samples);
        assert_eq!(spectrogram.frames, 400);
        let hash = spectrogram
            .values
            .iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
                (h ^ u64::from(v.to_bits())).wrapping_mul(1_099_511_628_211)
            });
        assert_eq!(hash, golden, "{bins} bins");
    }
}

/// `sin` of a binary32 angle by the contract function, widened and rounded once: the pinned tests' signals must not depend on the
/// platform's `sinf`, whose last bit differs between glibc on x86_64, glibc on aarch64 and Apple's libm.
fn contract_sin(angle: f32) -> f32 {
    tenta_numerics::tenta_sin(f64::from(angle)) as f32
}

/// A deterministic test signal: a linear congruential noise of `speech` samples followed by `silence` exact zeros.
fn noise_then_silence(speech: usize, silence: usize) -> Vec<f32> {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut out: Vec<f32> = (0..speech)
        .map(|n| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = ((state >> 40) as f32 / 16_777_216.0 - 0.5) * 0.4;
            noise + 0.3 * contract_sin(n as f32 * 0.05)
        })
        .collect();
    out.resize(speech + silence, 0.0);
    out
}

/// FNV-1a over the bit patterns of the values.
fn bits_hash(values: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// The log-mel's bits are pinned: the hashes below are of the front end through the contract functions of `tenta-numerics` (re-pinned once on
/// 2026-11-05 when the platform's `libm` left the front end and the signals), the same on x86_64, aarch64 Linux and Apple; before that they were taken from the scalar frame-at-a-time transform before the
/// transform ran eight frames in the lanes of a vector, so a change of the arithmetic order or of a rounding anywhere
/// in the front end fails here (and not only a change large enough to leave the reference test's tolerance).
#[test]
fn the_log_mel_bits_are_pinned() {
    let cases: [(usize, usize, usize); 5] = [
        (16_000, 0, 80),
        (41_003, 0, 80),
        (24_640, 20_000, 80),
        (3_000, 61_000, 128),
        (1_599, 0, 80),
    ];
    let mut got = Vec::new();
    for (speech, silence, bins) in cases {
        let bank = MelBank::new(bins).expect("a bank");
        let spectrogram = Spectrogram::compute(&bank, &noise_then_silence(speech, silence));
        got.push(bits_hash(&spectrogram.values));
    }
    let expected: [u64; 5] = [
        0x9179_0261_19ed_33d8,
        0x0f32_f6d8_c49c_a511,
        0x099c_16e4_edb1_a901,
        0xac10_0804_81f7_2a97,
        0x1927_db5d_111a_179a,
    ];
    assert_eq!(got, expected.to_vec(), "{got:#x?}");
}

/// The `.npy` file `reference_harness.py` writes (version 1, little-endian `f32`): the values after the header.
fn read_npy_f32(path: &std::path::Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("the npy file");
    let header = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    bytes[10 + header..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// **The 128-bin log-mel and the window arithmetic against the Hugging Face Qwen3-ASR extractor.** Each clip is padded as
/// the reference pads it (`asr_window::padded_samples`), its log-mel taken with `Spectrogram::compute`, and every valid
/// frame compared with the extractor's output retained by `evidence/TF-P02-104/qwen3-asr/reference_harness.py`; the valid
/// frames and the rows are those the reference reports. `TENTA_QWEN3ASR_REF=<dir with clip-*.mel.npy>`,
/// `TENTA_QWEN3ASR_CLIPS=<dir with clip-*.wav>`; run by hand with `--ignored`.
#[test]
#[ignore = "reads the retained reference outputs; run by hand with TENTA_QWEN3ASR_REF and TENTA_QWEN3ASR_CLIPS"]
fn the_128_bin_log_mel_matches_the_retained_qwen3_asr_extractor() {
    use crate::asr_window::{padded_samples, rows_for_frames, valid_frames};
    let reference = std::path::PathBuf::from(
        std::env::var("TENTA_QWEN3ASR_REF").expect("the reference directory"),
    );
    let clips = std::path::PathBuf::from(
        std::env::var("TENTA_QWEN3ASR_CLIPS").expect("the clip directory"),
    );
    let bank = MelBank::new(128).expect("a bank");
    for (name, valid, rows) in [
        ("15s", 1_541_usize, 201_usize),
        ("35s", 3_600, 468),
        ("75s", 7_702, 1_002),
        ("84s", 8_400, 1_092),
    ] {
        let wav = std::fs::read(clips.join(format!("clip-{name}.wav"))).expect("the clip");
        let samples = to_16k_mono(&wav, &Limits::default()).expect("the clip decodes");
        assert_eq!(valid_frames(samples.len()), valid, "{name}");
        assert_eq!(rows_for_frames(valid), rows, "{name}");
        let spectrogram = Spectrogram::compute(&bank, &padded_samples(&samples));
        let want = read_npy_f32(&reference.join(format!("clip-{name}.mel.npy")));
        let stride = want.len() / 128;
        let mut worst = 0.0_f32;
        for bin in 0..128 {
            for frame in 0..spectrogram.frames.min(stride) {
                let got = spectrogram.values[bin * spectrogram.frames + frame];
                worst = worst.max((got - want[bin * stride + frame]).abs());
            }
        }
        eprintln!(
            "QWEN3ASR MEL {name}: {} frames of ours, {stride} of the reference, worst absolute difference {worst:e}",
            spectrogram.frames
        );
        assert!(worst < 5e-5, "{name}: {worst}");
    }
}
