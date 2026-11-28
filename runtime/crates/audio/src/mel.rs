// =============================================================================
// File: mel.rs
// Description: Whisper's log-mel spectrogram: reflect-padded 400-sample Hann frames at a hop of 160, a 201-bin power spectrum, Slaney mel filters, log10 with an 8-decade floor below the maximum, scaled to about [-1, 1].
// Example: let spectrogram = tenta_audio::mel::Spectrogram::compute(&bank, &padded_samples);
// =============================================================================

use core::f64::consts::TAU;
use tenta_numerics::{tenta_cos, tenta_exp, tenta_ln, tenta_log10_f32, tenta_sin};

use tenta_cpu_simd::{Avx2, Isa, SimdKernel};

/// The analysis window, in samples.
pub const N_FFT: usize = 400;
/// The hop between frames, in samples.
pub const HOP: usize = 160;
/// The power-spectrum bins of one frame.
pub const N_BINS: usize = N_FFT / 2 + 1;
/// Samples in one 30 s window.
pub const WINDOW_SAMPLES: usize = 480_000;
/// Frames in one 30 s window.
pub const WINDOW_FRAMES: usize = WINDOW_SAMPLES / HOP;
/// The floor under the logarithm.
const FLOOR: f32 = 1e-10;

/// **The mel filter bank**: `bins` triangular filters over the 201 FFT bins, Slaney scale and Slaney area
/// normalisation (`librosa.filters.mel(sr=16000, n_fft=400, htk=False, norm="slaney")`), computed in `f64` from the
/// formula and stored as `f32`. No filter file is shipped with the code.
#[derive(Clone, Debug)]
pub struct MelBank {
    bins: usize,
    weights: Vec<f32>,
    /// Per filter, the half-open range of FFT bins its weights are nonzero in; outside it a weight is exactly zero and adds exactly nothing to a sum.
    bands: Vec<(usize, usize)>,
}

fn hz_to_mel(hz: f64) -> f64 {
    const LINEAR: f64 = 200.0 / 3.0;
    const BREAK_HZ: f64 = 1000.0;
    if hz < BREAK_HZ {
        hz / LINEAR
    } else {
        BREAK_HZ / LINEAR + tenta_ln(hz / BREAK_HZ) / (tenta_ln(6.4) / 27.0)
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    const LINEAR: f64 = 200.0 / 3.0;
    const BREAK_MEL: f64 = 1000.0 / LINEAR;
    if mel < BREAK_MEL {
        mel * LINEAR
    } else {
        1000.0 * tenta_exp((mel - BREAK_MEL) * (tenta_ln(6.4) / 27.0))
    }
}

impl MelBank {
    /// The bank for `bins` filters (80 for every Whisper but large-v3, 128 for it); `None` for zero.
    #[must_use]
    pub fn new(bins: usize) -> Option<Self> {
        if bins == 0 || bins > 512 {
            return None;
        }
        let top = hz_to_mel(8_000.0);
        let edges: Vec<f64> = (0..bins + 2)
            .map(|i| mel_to_hz(top * i as f64 / (bins + 1) as f64))
            .collect();
        let frequencies: Vec<f64> = (0..N_BINS)
            .map(|k| k as f64 * 16_000.0 / N_FFT as f64)
            .collect();
        let mut weights = Vec::with_capacity(bins * N_BINS);
        for window in edges.windows(3) {
            let (lower, centre, upper) = (
                window.first().copied().unwrap_or(0.0),
                window.get(1).copied().unwrap_or(0.0),
                window.get(2).copied().unwrap_or(0.0),
            );
            let normalise = 2.0 / (upper - lower);
            for &frequency in &frequencies {
                let rising = (frequency - lower) / (centre - lower);
                let falling = (upper - frequency) / (upper - centre);
                weights.push((rising.min(falling).max(0.0) * normalise) as f32);
            }
        }
        let bands = weights
            .as_chunks::<N_BINS>()
            .0
            .iter()
            .map(|filter| {
                let first = filter.iter().position(|w| *w != 0.0).unwrap_or(0);
                let end = filter
                    .iter()
                    .rposition(|w| *w != 0.0)
                    .map_or(0, |last| last + 1);
                (first, end.max(first))
            })
            .collect();
        Some(Self {
            bins,
            weights,
            bands,
        })
    }

    /// The filter count.
    #[must_use]
    pub const fn bins(&self) -> usize {
        self.bins
    }
}

/// Frames transformed side by side: the lanes of one vector of `f64` (an eight-lane array is two AVX2 or one AVX-512 vector).
const LANES: usize = 8;

/// One complex value of each of [`LANES`] frames. A lane never reads another lane's value, so a frame's transform is
/// the scalar transform of that frame, operation for operation.
#[derive(Clone, Copy)]
struct Lanes {
    re: [f64; LANES],
    im: [f64; LANES],
}

impl Lanes {
    const ZERO: Self = Self {
        re: [0.0; LANES],
        im: [0.0; LANES],
    };
}

/// A complex twiddle factor.
#[derive(Clone, Copy)]
struct Complex {
    re: f64,
    im: f64,
}

/// One recursion level of the FFT: its radix and the tables that level reads.
struct Level {
    radix: usize,
    /// The length of the sub-transform this level combines.
    n: usize,
    /// `w[(r * k * step) % length]` at `r * m + k`, the twiddle of sub-transform `r`, output `k`.
    twist: Vec<Complex>,
    /// `w[(r * q * (length / radix)) % length]` at `r * radix + q`, the radix-point transform.
    butterfly: Vec<Complex>,
    /// Where in the output each sub-transform of this level starts.
    starts: Vec<usize>,
}

/// A mixed-radix complex FFT of one fixed length, for the 400-point frame (5 x 5 x 2^4), decimation in time, over
/// [`LANES`] frames at once. Every twiddle is a table entry computed once, so a transform does no index arithmetic, and
/// the recursion of the definition is unrolled into a table of leaves and a loop over levels (a body that recurses
/// cannot be inlined into the vector entry that compiles it with the wider instructions).
struct Fft {
    levels: Vec<Level>,
    /// `(input index, output index)` of the length-one transforms.
    leaves: Vec<(usize, usize)>,
}

impl Fft {
    #[allow(clippy::indexing_slicing)]
    fn new(length: usize) -> Self {
        let mut factors = Vec::new();
        let mut rest = length;
        for prime in [5_usize, 3, 2] {
            while rest.is_multiple_of(prime) {
                factors.push(prime);
                rest /= prime;
            }
        }
        if rest > 1 {
            factors.push(rest);
        }
        let twiddles: Vec<Complex> = (0..length)
            .map(|k| {
                let angle = -TAU * k as f64 / length as f64;
                Complex {
                    re: tenta_cos(angle),
                    im: tenta_sin(angle),
                }
            })
            .collect();
        let mut levels = Vec::new();
        let mut n = length;
        for &radix in &factors {
            let m = n / radix;
            let step = length / n;
            let twist = (0..radix)
                .flat_map(|r| (0..m).map(move |k| (r * k * step) % length))
                .map(|index| twiddles[index])
                .collect();
            let butterfly = (0..radix)
                .flat_map(|r| (0..radix).map(move |q| (r * q * (length / radix)) % length))
                .map(|index| twiddles[index])
                .collect();
            levels.push(Level {
                radix,
                n,
                twist,
                butterfly,
                starts: Vec::new(),
            });
            n = m;
        }
        let mut leaves = Vec::new();
        Self::plan(&mut levels, &mut leaves, 0, 0, 1, 0, length);
        Self { levels, leaves }
    }

    /// Walks the recursion of the definition once: a sub-transform of `n` points reading the input from `offset` at
    /// `stride` and writing the output from `position`.
    #[allow(clippy::indexing_slicing)]
    fn plan(
        levels: &mut [Level],
        leaves: &mut Vec<(usize, usize)>,
        depth: usize,
        offset: usize,
        stride: usize,
        position: usize,
        n: usize,
    ) {
        if n == 1 {
            leaves.push((offset, position));
            return;
        }
        let radix = levels[depth].radix;
        levels[depth].starts.push(position);
        let m = n / radix;
        for r in 0..radix {
            Self::plan(
                levels,
                leaves,
                depth + 1,
                offset + r * stride,
                stride * radix,
                position + r * m,
                m,
            );
        }
    }

    /// The transform of the `N_FFT` points of `input`, [`LANES`] frames at once, written to `output`. The arithmetic of
    /// each lane is, operation for operation, the scalar definition's: the same products, the same sums in the same
    /// order, no fused multiply-add.
    #[inline(always)]
    #[allow(clippy::indexing_slicing)]
    fn run(&self, input: &[Lanes], output: &mut [Lanes]) {
        for &(from, to) in &self.leaves {
            output[to] = input[from];
        }
        for level in self.levels.iter().rev() {
            let (radix, m) = (level.radix, level.n / level.radix);
            debug_assert!(radix <= 8, "a radix past the fixed scratch");
            for &start in &level.starts {
                let node = &mut output[start..start + level.n];
                let mut combined = [Lanes::ZERO; 8];
                for k in 0..m {
                    for (r, slot) in combined.iter_mut().take(radix).enumerate() {
                        let w = level.twist[r * m + k];
                        let x = node[r * m + k];
                        for l in 0..LANES {
                            slot.re[l] = x.re[l] * w.re - x.im[l] * w.im;
                            slot.im[l] = x.re[l] * w.im + x.im[l] * w.re;
                        }
                    }
                    for q in 0..radix {
                        let mut sum = Lanes::ZERO;
                        for (r, x) in combined.iter().take(radix).enumerate() {
                            let w = level.butterfly[r * radix + q];
                            for l in 0..LANES {
                                sum.re[l] += x.re[l] * w.re - x.im[l] * w.im;
                                sum.im[l] += x.re[l] * w.im + x.im[l] * w.re;
                            }
                        }
                        node[q * m + k] = sum;
                    }
                }
            }
        }
    }
}

/// The transform of one group of frames as a dispatched kernel: the scalar body is the definition, the vector levels
/// compile the same body with their instructions available.
struct Transform<'a> {
    fft: &'a Fft,
    input: &'a [Lanes],
    output: &'a mut [Lanes],
}

impl SimdKernel for Transform<'_> {
    type Output = ();

    #[inline(always)]
    fn scalar(self) {
        self.fft.run(self.input, self.output);
    }

    #[inline(always)]
    fn avx2(self, token: Avx2) {
        let _ = token;
        self.fft.run(self.input, self.output);
    }
}

/// **A log-mel spectrogram**: `bins` rows of `frames` values, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Spectrogram {
    /// The mel filters.
    pub bins: usize,
    /// The frames.
    pub frames: usize,
    /// `bins x frames`, row-major.
    pub values: Vec<f32>,
}

impl Spectrogram {
    /// **The log-mel of all of `samples`** (16 kHz mono). `len / 160` frames: the signal is reflect-padded 200 samples each
    /// side, framed at a hop of 160 over a periodic Hann window, and the last frame is dropped. The
    /// result is `(log10(max(mel, 1e-10)) clamped to 8 decades under the maximum over the **whole** input + 4) / 4`,
    /// as Whisper computes it on the complete (zero-padded) audio before cutting windows out of it.
    #[must_use]
    #[allow(clippy::indexing_slicing)]
    pub fn compute(bank: &MelBank, samples: &[f32]) -> Self {
        let frames = samples.len() / HOP;
        let mut power = vec![0.0_f32; frames * N_BINS];
        let fft = Fft::new(N_FFT);
        let isa = Isa::detect();
        let window: Vec<f64> = (0..N_FFT)
            .map(|n| 0.5 - 0.5 * tenta_cos(TAU * n as f64 / N_FFT as f64))
            .collect();
        let reflect = |index: i64| -> f64 {
            let last = samples.len() as i64 - 1;
            if last < 0 {
                return 0.0;
            }
            let mut i = index;
            if i < 0 {
                i = -i;
            }
            if i > last {
                i = 2 * last - i;
            }
            f64::from(samples[i.clamp(0, last) as usize])
        };
        // Frames are independent: threads pull chunks of them from one queue (a clip padded with
        // silence has all its speech in the first few chunks, so fixed runs left most threads idle),
        // and a frame of exact zeros (the padding of a short clip) has a zero spectrum, so it is not
        // transformed.
        const CHUNK_FRAMES: usize = 16;
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, 16);
        let mut silent = vec![false; frames];
        let queue = std::sync::Mutex::new(
            power
                .chunks_mut(CHUNK_FRAMES * N_BINS)
                .zip(silent.chunks_mut(CHUNK_FRAMES))
                .enumerate(),
        );
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let (fft, window, reflect, queue, isa) = (&fft, &window, &reflect, &queue, isa);
                scope.spawn(move || {
                    let mut frame = vec![Lanes::ZERO; N_FFT];
                    let mut spectrum = vec![Lanes::ZERO; N_FFT];
                    loop {
                        let next = queue
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .next();
                        let Some((chunk, (powers, flags))) = next else {
                            return;
                        };
                        for (group, group_flags) in flags.chunks_mut(LANES).enumerate() {
                            let mut any = [false; LANES];
                            for (n, point) in frame.iter_mut().enumerate() {
                                for (lane, nonzero) in any.iter_mut().enumerate() {
                                    let re = if lane < group_flags.len() {
                                        let t = chunk * CHUNK_FRAMES + group * LANES + lane;
                                        let index = (t * HOP + n) as i64 - (N_FFT / 2) as i64;
                                        reflect(index) * window[n]
                                    } else {
                                        0.0
                                    };
                                    *nonzero |= re != 0.0;
                                    point.re[lane] = re;
                                }
                            }
                            // a frame of exact zeros has a zero spectrum and is not read; a group of them is not transformed
                            if any.iter().any(|&nonzero| nonzero) {
                                isa.dispatch(Transform {
                                    fft,
                                    input: &frame,
                                    output: &mut spectrum,
                                });
                            }
                            for (lane, flag) in group_flags.iter_mut().enumerate() {
                                if !any[lane] {
                                    *flag = true;
                                    continue;
                                }
                                let row = (group * LANES + lane) * N_BINS;
                                for k in 0..N_BINS {
                                    let (re, im) = (spectrum[k].re[lane], spectrum[k].im[lane]);
                                    powers[row + k] = (re * re + im * im) as f32;
                                }
                            }
                        }
                    }
                });
            }
        });
        let mut values = vec![0.0_f32; bank.bins * frames];
        let run_bins = bank.bins.div_ceil(workers).max(1);
        let silent_log = tenta_log10_f32(FLOOR);
        let highest = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (chunk, rows) in values.chunks_mut(run_bins * frames).enumerate() {
                let (power, silent) = (&power, &silent);
                handles.push(scope.spawn(move || {
                    let mut highest = f32::NEG_INFINITY;
                    for (local, row) in rows.chunks_mut(frames).enumerate() {
                        let b = chunk * run_bins + local;
                        let (first, end) = bank.bands[b];
                        let filter = &bank.weights[b * N_BINS + first..b * N_BINS + end];
                        for t in 0..frames {
                            let log = if silent[t] {
                                silent_log
                            } else {
                                let column = &power[t * N_BINS + first..t * N_BINS + end];
                                let mut sum = 0.0_f32;
                                for (w, p) in filter.iter().zip(column) {
                                    sum += w * p;
                                }
                                tenta_log10_f32(sum.max(FLOOR))
                            };
                            highest = highest.max(log);
                            row[t] = log;
                        }
                    }
                    highest
                }));
            }
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap_or(f32::NEG_INFINITY))
                .fold(f32::NEG_INFINITY, f32::max)
        });
        let floor = highest - 8.0;
        for value in &mut values {
            *value = (value.max(floor) + 4.0) / 4.0;
        }
        Self {
            bins: bank.bins,
            frames,
            values,
        }
    }

    /// **One window of `WINDOW_FRAMES` frames starting at `start`**, row-major `bins x 3000`, frames past the
    /// spectrogram's end zero. A spectrogram computed over the audio with 30 s of zeros appended has no such frames for
    /// any window that starts inside the audio.
    #[must_use]
    pub fn window(&self, start: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.bins * WINDOW_FRAMES];
        for (b, row) in out
            .as_chunks_mut::<WINDOW_FRAMES>()
            .0
            .iter_mut()
            .enumerate()
        {
            let from = b * self.frames + start.min(self.frames);
            let to = b * self.frames + (start + WINDOW_FRAMES).min(self.frames);
            let source = self.values.get(from..to.max(from)).unwrap_or_default();
            for (slot, value) in row.iter_mut().zip(source) {
                *slot = *value;
            }
        }
        out
    }
}
