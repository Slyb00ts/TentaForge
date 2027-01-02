// =============================================================================
// File: platform.rs
// Description: The device the plugin layer runs on: the Metal device on an Apple target with the
//              `apple-gpu` feature, and an uninhabited type everywhere else.
// Example: let device = platform::PlatformDevice::open_default()?;
// =============================================================================

//! The plugin layer (`executor`, `plugin`, `hosting`) compiles on every target, so its tables,
//! its declaration and its refusals are tested by the Linux workspace gate. What it needs from the
//! device is this module's handful of methods. Off Apple, [`PlatformDevice`] and
//! [`PlatformBuffer`] have no values: [`PlatformDevice::open_default`] refuses with
//! [`crate::error::MetalError::NoDevice`], and every method after it is unreachable by
//! construction rather than by a runtime check.

pub(crate) use imp::{
    ChainPass, PlatformBuffer, PlatformDevice, PlatformEngine, PlatformInFlight, PlatformKeptRun,
    PlatformPromise, device_allocated_bytes, kernel_release, kernel_reserve_bytes, os_page_counts,
    page_bytes, process_footprint_bytes, tower_working_set, wired_bytes,
};

/// **What a prompt call takes of its paired tower seat** (ABI 38): the call's plan against the
/// tower seat's windows, and the half rows of the tower seat from the plan's first row on.
#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
pub(crate) struct ImageCall<'t> {
    pub(crate) plan: &'t tenta_schedule::image_rows::CallPlan,
    pub(crate) rows: &'t [u8],
}

/// **One seat's chunk of a packed prompt pass**: its tokens from position `first` on, the image rows that stand in for some
/// of them where its model has a tower attached, and what its last row answers.
#[derive(Clone, Copy)]
#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
pub(crate) struct PackedPrompt<'t> {
    pub(crate) seat: usize,
    pub(crate) first: usize,
    pub(crate) tokens: &'t [u32],
    pub(crate) images: Option<&'t ImageCall<'t>>,
    pub(crate) pick: Pick,
    /// A chunk of its seat's prompt, or a decode row that rides the pass.
    pub(crate) kind: tenta_pool_runtime::RunKind,
}

/// **What a pass answers for one of its rows**: its logits, its greedy pick
/// (`GreedyPickRepr::of_row`) or its sampled pick (`SampledPickRepr::of_row` under the given
/// parameters, the generator counter being the row's own), the last two computed on the device;
/// or nothing at all.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub(crate) enum Pick {
    #[default]
    Logits,
    Greedy,
    Sampled(tenta_device::plugin::repr::SamplingParamsRepr),
    /// (ABI 46) the judged pick (`SpeculativePickRepr::of_row` under the row's parameters) of the draft token behind the
    /// row; a run's last row has none and answers its plain draw.
    Judged(
        tenta_device::plugin::repr::SamplingParamsRepr,
        Option<tenta_device::plugin::repr::DraftProposalRepr>,
    ),
    /// **The row answers nothing** (ABI 65: a prompt chunk without `PREFILL_CHUNK_DECIDES`, and every
    /// pass of a prompt before its last): a pass whose every answered row is so runs no output norm,
    /// no head and no pick, and answers no row. Every other row's bits are the same (no kernel of the
    /// layers reads what the head writes).
    Nothing,
}

#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
impl Pick {
    /// Whether the row's logits are answered rather than picked.
    pub(crate) const fn answers_logits(self) -> bool {
        matches!(self, Self::Logits)
    }

    /// Whether the row is greedy-picked.
    pub(crate) const fn is_greedy(self) -> bool {
        matches!(self, Self::Greedy)
    }

    /// Whether the row's token is drawn.
    pub(crate) const fn is_sampled(self) -> bool {
        matches!(self, Self::Sampled(_))
    }

    /// Whether the row judges a draft token.
    pub(crate) const fn is_judged(self) -> bool {
        matches!(self, Self::Judged(..))
    }

    /// **Whether a pass that answers `picked` (one entry an answered row) runs no head**: it answers
    /// at least one row and every one is [`Self::Nothing`].
    pub(crate) fn none_answered(picked: &[Self]) -> bool {
        #[cfg(test)]
        if HEAD_ON_EVERY_PASS.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        !picked.is_empty() && picked.iter().all(|pick| matches!(pick, Self::Nothing))
    }
}

/// Tests: **the walk before [`Pick::Nothing`]**, every pass running its head and its answer thrown away: the reference
/// a pass that answers nothing is held to, bit for bit.
#[cfg(test)]
pub(crate) static HEAD_ON_EVERY_PASS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Tests: **the passes that ran no head** since the process started (the dense and the hybrid engine).
#[cfg(test)]
#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
pub(crate) static HEADLESS_PASSES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Tests: counts a pass that runs no head.
#[cfg_attr(not(test), allow(unused_variables))]
#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
pub(crate) fn count_headless(headless: bool) {
    #[cfg(test)]
    if headless {
        HEADLESS_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// **What a pass answers** (ABI group 33), in answered-row order: an unflagged row's logits (one
/// vocabulary wide), a flagged row's greedy pick (`GreedyPickRepr::of_row` of the row), computed on
/// the device by `pick_rows_f32` (`crate::engine::read_answers`) so its logits never reach the host.
#[derive(Debug, Default)]
pub(crate) struct PassAnswers {
    /// How each answered row was answered (shorter, or empty: the rows past it answer their logits).
    pub(crate) picked: Vec<Pick>,
    /// The unflagged rows' logits, one after another.
    pub(crate) rows: Vec<f32>,
    /// The greedy-picked rows' picks, one after another.
    pub(crate) picks: Vec<tenta_device::plugin::repr::GreedyPickRepr>,
    /// The sampled rows' picks (ABI 45), one after another. A row answered so is in neither of the
    /// lists above.
    pub(crate) samples: Vec<tenta_device::plugin::repr::SampledPickRepr>,
    /// The judged rows' picks (ABI 46), one after another, in none of the lists above.
    pub(crate) judged: Vec<tenta_device::plugin::repr::SpeculativePickRepr>,
    pub(crate) vocabulary: usize,
    /// The bytes the host copied out of the device's buffers for these answers (read by the tests).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) read_bytes: usize,
}

#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
impl PassAnswers {
    /// **Answers of an engine with no device pick** (the speech decoder): every answered row's
    /// logits are `rows`, and the flagged ones are picked on the host by the same rule.
    pub(crate) fn picked_on_the_host(rows: &[f32], vocabulary: usize, picked: &[Pick]) -> Self {
        let mut answers = Self {
            picked: picked.to_vec(),
            vocabulary,
            read_bytes: rows.len() * 4,
            ..Self::default()
        };
        if vocabulary == 0 {
            return answers;
        }
        for (row, values) in rows.chunks_exact(vocabulary).enumerate() {
            match picked.get(row).copied().unwrap_or_default() {
                Pick::Greedy => answers
                    .picks
                    .push(tenta_device::plugin::repr::GreedyPickRepr::of_row(values)),
                Pick::Sampled(params) => {
                    answers
                        .samples
                        .push(tenta_device::plugin::repr::SampledPickRepr::of_row(
                            values, &params,
                        ))
                }
                Pick::Judged(params, draft) => {
                    answers
                        .judged
                        .push(tenta_device::plugin::repr::SpeculativePickRepr::of_row(
                            values,
                            &params,
                            draft.as_ref(),
                        ))
                }
                Pick::Logits => answers.rows.extend_from_slice(values),
                Pick::Nothing => {}
            }
        }
        answers
    }

    /// The answers of the rows after these: one pass after another.
    pub(crate) fn extend(&mut self, next: Self) {
        let answered = self.answered();
        if !next.picked.is_empty() {
            self.picked.resize(answered, Pick::Logits);
            self.picked.extend(next.picked);
        }
        self.rows.extend(next.rows);
        self.picks.extend(next.picks);
        self.samples.extend(next.samples);
        self.judged.extend(next.judged);
        self.vocabulary = next.vocabulary;
        self.read_bytes += next.read_bytes;
    }

    /// How many rows these answer.
    pub(crate) fn answered(&self) -> usize {
        self.picks.len()
            + self.samples.len()
            + self.judged.len()
            + self.rows.len().checked_div(self.vocabulary).unwrap_or(0)
    }

    /// The unflagged rows' logits, then the greedy picks, then the sampled ones, then the judged ones.
    pub(crate) fn into_parts(
        self,
    ) -> (
        Vec<f32>,
        Vec<tenta_device::plugin::repr::GreedyPickRepr>,
        Vec<tenta_device::plugin::repr::SampledPickRepr>,
        Vec<tenta_device::plugin::repr::SpeculativePickRepr>,
    ) {
        (self.rows, self.picks, self.samples, self.judged)
    }

    /// The logits of a pass that picked nothing.
    pub(crate) fn into_rows(self) -> Vec<f32> {
        self.rows
    }

    /// **The token the target chose at answered row `row`**, behind which its seat drafts next: the row's greedy pick or
    /// its draw, or `GreedyPickRepr::of_row`'s of its logits; `None` for a row that held no number or no candidate above
    /// negative infinity (a masked word is never a draft's anchor), or past the answers.
    pub(crate) fn token(&self, row: usize) -> Option<u32> {
        let kind = |at: usize| self.picked.get(at).copied().unwrap_or_default();
        let before = |same: fn(Pick) -> bool| (0..row).filter(|at| same(kind(*at))).count();
        match kind(row) {
            Pick::Greedy => self.picks.get(before(Pick::is_greedy))?.chosen(),
            Pick::Sampled(_) => {
                let draw = self.samples.get(before(Pick::is_sampled))?;
                (draw.token != tenta_device::plugin::repr::SampledPickRepr::NONE_TOKEN)
                    .then_some(draw.token)
            }
            Pick::Judged(..) => {
                let kept = self.judged.get(before(Pick::is_judged))?;
                (kept.token != tenta_device::plugin::repr::SampledPickRepr::NONE_TOKEN)
                    .then_some(kept.token)
            }
            Pick::Logits => {
                let at = before(Pick::answers_logits) * self.vocabulary;
                tenta_device::plugin::repr::GreedyPickRepr::of_row(
                    self.rows.get(at..at + self.vocabulary)?,
                )
                .chosen()
            }
            Pick::Nothing => None,
        }
    }
}

#[cfg(test)]
mod pass_answers_tests {
    use super::{PassAnswers, Pick};
    use tenta_device::plugin::repr::GreedyPickRepr;

    /// **A pass's greedy token of a row is `GreedyPickRepr::of_row`'s, and a row that names no token
    /// has none** (what a drafter's record of the target's choices reads, `note_selected`): a flagged
    /// row's pick, an unflagged row's logits through the rule, an all-NaN row through either road
    /// answering `None` (never token 0), and a row past the answers `None`.
    ///
    /// **Mutation.** Answer 0 for a no-token row, scan an unflagged row by another rule than
    /// `of_row` (an index-0-on-NaN rule), or count a flagged row among the rows: this fails.
    #[test]
    fn a_pass_answers_the_rules_token_and_none_for_a_row_of_nothing_but_nan() {
        let nan = f32::NAN;
        let vocabulary = 3;
        // Rows: 0 picked (a number), 1 logits [NaN, 2, 2], 2 picked all-NaN, 3 logits all NaN,
        // 4 logits [1, NaN, 4].
        let picked = vec![
            Pick::Greedy,
            Pick::Logits,
            Pick::Greedy,
            Pick::Logits,
            Pick::Logits,
        ];
        let rows = [[nan, 2.0, 2.0], [nan, nan, nan], [1.0, nan, 4.0]].concat();
        let picks = vec![
            GreedyPickRepr::of_row(&[0.5, 7.0, 7.0]),
            GreedyPickRepr::of_row(&[nan, nan, nan]),
        ];
        let answers = PassAnswers {
            picked,
            rows,
            picks,
            samples: Vec::new(),
            judged: Vec::new(),
            vocabulary,
            read_bytes: 0,
        };
        assert_eq!(answers.answered(), 5);
        assert_eq!(
            (0..6).map(|row| answers.token(row)).collect::<Vec<_>>(),
            vec![Some(1), Some(1), None, None, Some(2), None]
        );
    }

    /// **A drawn row answers its draw, and the rows behind it are read from their own places**: what a seat above
    /// temperature zero drafts next behind, so a round of such seats drafts in one pass. A draw of nothing answers `None`,
    /// and a row that answers nothing takes no place.
    ///
    /// **Mutation.** Read a drawn row as logits, or count it among them: this fails.
    #[test]
    fn a_drawn_row_answers_its_draw_and_moves_no_other_row() {
        use tenta_device::plugin::repr::{SampledPickRepr, SamplingParamsRepr};
        let drawn = |token| SampledPickRepr {
            token,
            candidates: 1,
            draws: 1,
            reserved: 0,
        };
        let sampled = Pick::Sampled(SamplingParamsRepr::default());
        let answers = PassAnswers {
            picked: vec![
                sampled,
                Pick::Logits,
                sampled,
                Pick::Nothing,
                Pick::Greedy,
                Pick::Logits,
                sampled,
            ],
            rows: [[0.0, 5.0, 1.0], [0.0, 1.0, 5.0]].concat(),
            picks: vec![GreedyPickRepr::of_row(&[9.0, 0.0, 0.0])],
            samples: vec![drawn(2), drawn(1), drawn(SampledPickRepr::NONE_TOKEN)],
            judged: Vec::new(),
            vocabulary: 3,
            read_bytes: 0,
        };
        assert_eq!(
            (0..8).map(|row| answers.token(row)).collect::<Vec<_>>(),
            vec![
                Some(2),
                Some(1),
                Some(1),
                None,
                Some(0),
                Some(2),
                None,
                None
            ]
        );
    }

    /// **A row picked on the host is picked by the same rule** (the Whisper decoder's road), a
    /// no-token row answering the no-token record.
    #[test]
    fn rows_picked_on_the_host_are_the_rules_picks() {
        let nan = f32::NAN;
        let rows = [[nan, nan], [3.0, 3.0], [nan, -1.0]].concat();
        let answers =
            PassAnswers::picked_on_the_host(&rows, 2, &[Pick::Greedy, Pick::Logits, Pick::Greedy]);
        let (kept, picks, ..) = answers.into_parts();
        assert_eq!(
            kept.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            [3.0_f32.to_bits(), 3.0_f32.to_bits()]
        );
        assert_eq!(
            picks,
            vec![
                GreedyPickRepr::of_row(&[nan, nan]),
                GreedyPickRepr::of_row(&[nan, -1.0])
            ]
        );
        assert_eq!(picks[0].token, GreedyPickRepr::NONE_TOKEN);
    }
}

/// The bytes the host copied out of the device for the answers the greedy and rows words delivered
/// since the last [`take_read_bytes`] (tests only).
#[cfg(test)]
static READ_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Counts the bytes copied out of the device for answers a word delivers (tests only).
#[cfg(test)]
pub(crate) fn note_read_bytes(bytes: usize) {
    READ_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::SeqCst);
}

/// The bytes counted since the last call, and the count started again (tests only; the real-model
/// tests read it, which a build without the Metal device does not compile).
#[cfg(test)]
#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
pub(crate) fn take_read_bytes() -> usize {
    READ_BYTES.swap(0, std::sync::atomic::Ordering::SeqCst)
}

/// The facts of the system default device, or `None` where there is no device this backend serves.
#[must_use]
pub fn default_device_facts() -> Option<crate::capability::DeviceFacts> {
    PlatformDevice::open_default()
        .ok()
        .map(|device| device.facts())
}

/// The tokens the MTP head drafts in one chain.
// read only by the Metal platform module, which a non-Apple build does not compile
#[cfg_attr(not(all(feature = "apple-gpu", target_os = "macos")), allow(dead_code))]
pub(crate) const MTP_DRAFT_DEPTH: usize = 4;

/// **What a buffer of the device is held as** (ADR-0069 step 2a): the class of the device's one ledger its bytes are an
/// account of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
// named only by the Metal modules, which a non-Apple build does not compile
#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
pub enum HeldAs {
    /// A model's weights: its arena, a drafter's own copy of its image, a second layout of a plane.
    Weights,
    /// A model's fixed part and everything no other class names: an engine's buffers, the pass scratch, a graph run's
    /// transient buffers, and under a pool of seats the caches and seat states cut at the seal.
    Fixed,
    /// A graph load's weights span and its seats' arenas, the class under its cap.
    Graph,
    /// The plugin memory API's allocations, an executor's ABI buffers among them.
    Ordinary,
    /// A buffer whose bytes a `Pool` account of the ledger already holds (a cache or a record under one byte budget,
    /// charged where the pool granted it): nothing more is charged here.
    Pooled,
}

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod imp {
    use crate::capability::DeviceFacts;
    use crate::device::{MetalBuffer, MetalDevice};
    use crate::error::MetalError;
    use crate::ffi;
    use crate::hybrid::DflashDrive;

    /// A promise of the device's fixed class, given back when it is dropped.
    pub(crate) struct PlatformPromise(crate::device::ClassPromise);

    #[cfg(test)]
    impl PlatformPromise {
        /// What the ledger still holds for the promise.
        pub(crate) fn left(&self) -> u64 {
            self.0.left()
        }
    }

    /// One opened Metal device and its command queue, with the graph kernels compiled on a load's first need, one engine an
    /// operand term count (place 0 `f32`, place 1 one binary16 term).
    pub(crate) struct PlatformDevice(
        MetalDevice,
        [std::sync::OnceLock<crate::graph_engine::GraphEngine>; 2],
    );

    impl PlatformDevice {
        pub(crate) fn open_default() -> Result<Self, MetalError> {
            MetalDevice::open_default().map(|device| Self(device, Default::default()))
        }

        /// **Whether the graph kernels of `operand_terms` compile on this device** (compiled now and kept, so a plan is answered
        /// only with a road the device runs).
        pub(crate) fn graph_engine_compiles(&self, operand_terms: u32) -> bool {
            self.engine(operand_terms).is_ok()
        }

        /// The graph kernels of `operand_terms`, compiled on the first need.
        fn engine(
            &self,
            operand_terms: u32,
        ) -> Result<&crate::graph_engine::GraphEngine, MetalError> {
            let place =
                self.1
                    .get(operand_terms as usize)
                    .ok_or_else(|| MetalError::InvalidShape {
                        kernel: "graph",
                        reason: "an operand term count the graph kernels do not compute".to_owned(),
                    })?;
            if place.get().is_none() {
                let engine = crate::graph_engine::GraphEngine::new(&self.0, operand_terms)?;
                let _ = place.set(engine);
            }
            place.get().ok_or(MetalError::NoDevice)
        }

        /// **What the device can still give, read now** ([`crate::seats::device_can_give`]): the
        /// placement report's `card_free` (S3's warm-up reads it before and after its passes).
        pub(crate) fn can_give(&self) -> u64 {
            crate::seats::device_can_give(&self.0)
        }

        /// **Runs the requests of one call of a tensor graph at once** (ADR-0045) on this device,
        /// request `i` in `arenas[i]` with `inputs[i]` and `outputs[i]`, all under the same
        /// symbols: the kernels are compiled on the first run, then kept. Answers the device time.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn run_graph(
            &self,
            program: &tenta_schedule::graph::GraphProgram,
            fused: &tenta_schedule::graph::FusedProgram,
            elided: &[(usize, usize)],
            groups: &[Vec<tenta_schedule::graph::GroupMember>],
            pads: &[(usize, [u64; 4])],
            symbols: &std::collections::BTreeMap<u32, (u64, u64)>,
            weight_offsets: &[u64],
            operand_terms: u32,
            bytes: &[crate::graph_host::ByteInput],
            kept: &mut PlatformKeptRun,
            arenas: &mut [&mut PlatformBuffer],
            weights: &mut PlatformBuffer,
            first: usize,
            in_flight: Option<&mut Option<PlatformInFlight>>,
            inputs: &[&[&[u8]]],
            outputs: &mut [&mut [&mut [u8]]],
        ) -> Result<f64, MetalError> {
            let engine = self.engine(operand_terms)?;
            let job = crate::graph_engine::GraphJob {
                program,
                fused,
                elided,
                groups,
                pads,
                symbols,
                weight_offsets,
                bytes,
            };
            {
                let mut arenas: Vec<&mut MetalBuffer> =
                    arenas.iter_mut().map(|arena| &mut arena.0).collect();
                let memory = crate::graph_engine::RunMemory {
                    kept: &mut kept.0,
                    arenas: &mut arenas,
                    weights: &mut weights.0,
                    first,
                    in_flight,
                };
                engine.run(&self.0, &job, memory, inputs, outputs)
            }
        }

        /// **The outputs of a finished enqueued graph call** (ABI 67): see
        /// [`crate::graph_engine::GraphEngine::read_outputs`].
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn read_graph_outputs(
            &self,
            program: &tenta_schedule::graph::GraphProgram,
            fused: &tenta_schedule::graph::FusedProgram,
            elided: &[(usize, usize)],
            groups: &[Vec<tenta_schedule::graph::GroupMember>],
            pads: &[(usize, [u64; 4])],
            symbols: &std::collections::BTreeMap<u32, (u64, u64)>,
            weight_offsets: &[u64],
            operand_terms: u32,
            bytes: &[crate::graph_host::ByteInput],
            kept: &PlatformKeptRun,
            first: usize,
            input_lengths: &[usize],
            outputs: &mut [&mut [&mut [u8]]],
            check: bool,
        ) -> Result<(), MetalError> {
            let engine = self
                .1
                .get(operand_terms as usize)
                .and_then(std::sync::OnceLock::get)
                .ok_or(MetalError::NoDevice)?;
            let job = crate::graph_engine::GraphJob {
                program,
                fused,
                elided,
                groups,
                pads,
                symbols,
                weight_offsets,
                bytes,
            };
            engine.read_outputs(&job, &kept.0, first, input_lengths, outputs, check)
        }

        pub(crate) fn facts(&self) -> DeviceFacts {
            let identity = self.0.identity();
            DeviceFacts {
                registry_id: identity.registry_id,
                // `open_default` refuses a device without an Apple family of at least 7.
                apple_family: identity.apple_family.unwrap_or(0),
                unified_memory: identity.unified_memory,
                recommended_working_set_bytes: identity.recommended_working_set_bytes,
                max_buffer_bytes: identity.max_buffer_bytes as u64,
            }
        }

        /// `currentAllocatedSize`: the device's own count of what is allocated on it.
        #[cfg(test)]
        pub(crate) fn allocated_bytes(&self) -> u64 {
            self.0.device_allocated_bytes() as u64
        }

        /// Actual allocated sizes of this process's owned Metal buffers across device fronts.
        pub(crate) fn owned_allocated_bytes(&self) -> u64 {
            self.0.ledger().allocated_bytes as u64
        }

        /// What the device's ledger holds promised and not backed now ([`MetalDevice::promised`]).
        pub(crate) fn promised(&self) -> u64 {
            self.0.promised()
        }

        /// The baseline of the device's reported free figure ([`MetalDevice::report_baseline`]).
        pub(crate) fn report_baseline(&self, headroom: u64, total: u64) -> u64 {
            self.0.report_baseline(headroom, total)
        }

        /// What the device's ledger has backed now ([`MetalDevice::backed`]).
        pub(crate) fn backed(&self) -> u64 {
            self.0.backed()
        }

        /// What makes the device's buffers resident ([`MetalDevice::resident_soon`]).
        pub(crate) fn resident_soon(&self) -> impl FnOnce() + Send + use<> {
            self.0.resident_soon()
        }

        /// What the device's ledger admits now ([`MetalDevice::room_now`]).
        pub(crate) fn room_now(&self) -> u64 {
            self.0.room_now()
        }

        /// **`refusal` naming the figure it was short of**: a room refusal is the report's
        /// ([`crate::refusal::AppleRefusal::PastReportedFree`]) where the report leaves less than the live room
        /// ([`MetalDevice::short_of`]); every other refusal as it is.
        pub(crate) fn named(
            &self,
            refusal: crate::refusal::AppleRefusal,
        ) -> crate::refusal::AppleRefusal {
            self.0.named(refusal)
        }

        /// A promise of the device's fixed class no buffer backs ([`MetalDevice::promise_fixed`]): `Err` of the room
        /// the ledger has, with nothing taken, when it does not hold `bytes`.
        pub(crate) fn promise_fixed(&self, bytes: u64) -> Result<PlatformPromise, u64> {
            self.0
                .promise_fixed(bytes)
                .map(PlatformPromise)
                .map_err(|shortfall| shortfall.free)
        }

        /// A promise of `bytes` of the graph class ([`MetalDevice::promise`]): `Err` of the ledger's shortfall, with
        /// nothing taken.
        pub(crate) fn promise_graph(
            &self,
            bytes: u64,
        ) -> Result<PlatformPromise, tenta_cache::one_budget::Shortfall> {
            self.0
                .promise(super::HeldAs::Graph, bytes)
                .map(PlatformPromise)
        }

        /// A buffer of `bytes` taken off `promise` ([`MetalDevice::allocate_promised`]).
        pub(crate) fn allocate_promised(
            &self,
            promise: &mut PlatformPromise,
            bytes: usize,
        ) -> Result<PlatformBuffer, MetalError> {
            self.0
                .allocate_promised(&mut promise.0, bytes)
                .map(PlatformBuffer)
        }

        /// A buffer of `bytes` held as `holding` of the device's ledger ([`MetalDevice::allocate_as`]).
        pub(crate) fn allocate_as(
            &self,
            holding: super::HeldAs,
            bytes: usize,
        ) -> Result<PlatformBuffer, MetalError> {
            self.0.allocate_as(holding, bytes).map(PlatformBuffer)
        }

        /// **Builds a sealed graph load's chain pipelines** ([`crate::graph_engine::GraphEngine::prepare`])
        /// with the list of a request at the largest extents the program admits, and keeps that list
        /// in `kept`. Answers how many pipelines were built.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn graph_prepare(
            &self,
            program: &tenta_schedule::graph::GraphProgram,
            fused: &tenta_schedule::graph::FusedProgram,
            elided: &[(usize, usize)],
            groups: &[Vec<tenta_schedule::graph::GroupMember>],
            pads: &[(usize, [u64; 4])],
            weight_offsets: &[u64],
            operand_terms: u32,
            bytes: &[crate::graph_host::ByteInput],
            kept: &mut PlatformKeptRun,
        ) -> Result<usize, MetalError> {
            let engine = self.engine(operand_terms)?;
            let symbols: std::collections::BTreeMap<u32, (u64, u64)> = program
                .symbol_bounds
                .iter()
                .map(|(symbol, (_, most))| (*symbol, (*most, *most)))
                .collect();
            let job = crate::graph_engine::GraphJob {
                program,
                fused,
                elided,
                groups,
                pads,
                symbols: &symbols,
                weight_offsets,
                bytes,
            };
            engine.prepare(&self.0, &job, &mut kept.0)
        }

        /// **What a graph load holds for its runs, made at its seal**
        /// ([`crate::graph_engine::KeptRun::at_load`]): the tap weights of `filters` in a buffer of
        /// `tap` bytes, for each of `seats` seats an inputs buffer of `inputs` bytes and an
        /// outputs buffer of `outputs`, and `seats + 1` stand-ins of `stand_in` bytes, all taken
        /// off `promise` (the graph class where there is none). `Err` with nothing kept: `true`
        /// where no later seal can succeed (the filters do not lie in the weights), `false` for
        /// an allocation the device refused.
        pub(crate) fn graph_kept_at_load(
            &self,
            mut promise: Option<&mut PlatformPromise>,
            filters: &[crate::graph_host::TapFilter],
            weights: &PlatformBuffer,
            seats: usize,
            [inputs, outputs, tap, stand_in]: [usize; 4],
        ) -> Result<PlatformKeptRun, bool> {
            let mut make = |bytes: usize| -> Result<MetalBuffer, bool> {
                match promise.as_mut() {
                    Some(promise) => self.0.allocate_promised(&mut promise.0, bytes),
                    None => self.0.allocate_as(super::HeldAs::Graph, bytes),
                }
                .map_err(|_| false)
            };
            let taps = make(tap)?;
            let mut made_inputs = Vec::with_capacity(seats);
            let mut made_outputs = Vec::with_capacity(seats);
            for _ in 0..seats {
                made_inputs.push(make(inputs)?);
                made_outputs.push(make(outputs)?);
            }
            let mut stand_ins = Vec::with_capacity(seats + 1);
            for _ in 0..=seats {
                stand_ins.push(make(stand_in)?);
            }
            crate::graph_engine::KeptRun::at_load(
                filters,
                taps,
                &weights.0,
                made_inputs,
                made_outputs,
                stand_ins,
            )
            .map(PlatformKeptRun)
            .map_err(|_| true)
        }

        /// **Makes the process's Metal library and pipelines, once a process** (the memory contract's C1.6): the first
        /// `KernelSet::compile` grows `currentAllocatedSize` by what Metal keeps of them (5,505,024 B on an M5 Max), a later
        /// one by nothing and a drop gives nothing back, so it is the driver's part, paid once whatever the models. Made at
        /// the process's first allocation, as a CUDA context is, it is what the host's device probe reads past the bytes
        /// it holds. A device the known-answer self-test refuses is refused by name at the engine's cut, not here.
        pub(crate) fn make_library(&self) {
            static LIBRARY: std::sync::Once = std::sync::Once::new();
            LIBRARY.call_once(|| {
                let before = self.0.device_allocated_bytes();
                let _ = crate::kernels::KernelSet::compile(&self.0);
                // what the device counts for them is a holding of its fixed class, kept for the process's life
                self.0
                    .hold_library(self.0.device_allocated_bytes().saturating_sub(before) as u64);
            });
        }

        /// Commits one command buffer with no work to the device's queue and waits for it: the
        /// device's own completion, not an answer made up on this side.
        pub(crate) fn submit_empty(&self) -> Result<(), MetalError> {
            self.0.run(&[]).map(|_| ())
        }

        /// The Metal device itself, for the engine that runs on it.
        pub(crate) fn metal(&self) -> &MetalDevice {
            &self.0
        }
    }

    /// One shared-storage buffer, charged to its device's ledger until dropped, and zeroed when
    /// dropped: whichever path releases it, nothing that later reuses the memory reads what it
    /// held. The page padding past the requested length is never written, so it is still Metal's
    /// zero fill.
    pub(crate) struct PlatformBuffer(MetalBuffer);

    /// **A graph call committed and not yet waited on** (ABI 67): dropped unfinished, it waits.
    pub(crate) type PlatformInFlight = crate::device::MetalInFlight;

    /// What a graph load keeps between its runs ([`crate::graph_engine::KeptRun`]): the dispatch
    /// lists of its last request shapes and a run's transient buffers.
    #[derive(Default)]
    pub(crate) struct PlatformKeptRun(crate::graph_engine::KeptRun);

    impl Drop for PlatformKeptRun {
        /// The last request's bytes are zero before the buffers go back, as a seat's arena's are.
        fn drop(&mut self) {
            self.0.wipe();
        }
    }

    impl Drop for PlatformBuffer {
        fn drop(&mut self) {
            self.0.as_bytes_mut().fill(0);
        }
    }

    impl PlatformBuffer {
        pub(crate) fn len(&self) -> usize {
            self.0.byte_len()
        }

        pub(crate) fn allocated_bytes(&self) -> u64 {
            self.0.allocated_bytes() as u64
        }

        pub(crate) fn bytes(&self) -> &[u8] {
            self.0.as_bytes()
        }

        pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
            self.0.as_bytes_mut()
        }

        /// The buffer as a load's writes and the crew that checks them reach it.
        pub(crate) fn load_memory(&self) -> std::sync::Arc<dyn crate::load_check::ArenaBytes> {
            std::sync::Arc::new(self.0.shared_memory())
        }

        /// The Metal buffer itself, for the engine that reads it in place.
        pub(crate) fn metal(&self) -> &MetalBuffer {
            &self.0
        }
    }

    /// **The model engine cut for one sealed model**, behind the plugin layer's platform seam: the
    /// dense engine (`crate::engine`) for the dense schedule class, the hybrid one
    /// (`crate::hybrid`) for the mixed class ADR-0016 gives the recurrence-and-attention models.
    ///
    /// Each engine is boxed: the plugin keeps a fixed table of these records (page-charged at its
    /// full size), and an engine carries the state of every drafter it may be lent.
    /// A chained round on the device (ABI 44 group 41).
    pub(crate) type ChainPass = crate::engine::ChainPass;

    pub(crate) enum PlatformEngine {
        Dense(Box<crate::engine::DenseEngine>),
        Hybrid(Box<crate::hybrid::HybridEngine>),
        Encoder(Box<crate::encoder::EncoderEngine>),
        Speech(Box<crate::whisper::WhisperEngine>),
        /// A Piper voice (ADR-0016 amendment of 2026-11-01): no seat, no window; it answers group 34.
        Voice(Box<crate::vits::VoiceEngine>),
        /// **A seated speech model streamed a patch at a time** (VoxCPM2, ADR-0071): group 51's words, its seats' keys and
        /// values blocks of `P` and its stream state a record beside them.
        // cut by `Self::cut` once the voxcpm2 profile's load path lands (this series' next step)
        Patches(Box<crate::voxcpm2::VoxEngine>),
        /// **NemoChonk Nano** (schedule class 7, TF-P02-142): 32 recurrent blocks and 8 sparse ones over three residual
        /// streams, a seat's state and its positions' extents records of `P`.
        Nano(Box<crate::nano::NanoEngine>),
        /// A Qwen3-VL vision tower (ADR-0016 amendment of 2026-11-01, kind 10): image windows in
        /// through group 32, image rows out in the seat's region.
        Vision(Box<crate::vision::VisionTowerModel>),
        /// A post-norm cross-encoder (ADR-0043 amendment of 2026-12-01, kind 15): whole sequences in
        /// through group 20, the first, last or mean hidden row out; a seat holds nothing between calls.
        PostNorm(Box<crate::post_norm::PostNormEngine>),
    }

    impl PlatformEngine {
        #[cfg(test)]
        pub(crate) fn report_host_backings(&self) {
            match self {
                Self::Dense(engine) => engine.report_host_backings(),
                Self::Hybrid(engine) => engine.report_host_backings(),
                Self::Encoder(engine) => engine.report_host_backings(),
                Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => {}
            }
        }

        /// **Cuts the engine of a resident voice** (ADR-0016 amendment of 2026-11-01): no seat, window
        /// or pool, so no workspace figure takes part; the tensors are read from `constants`.
        pub(crate) fn cut_voice(
            device: &PlatformDevice,
            metadata: &tenta_execution_artifact::ResidentMetadata,
            constants: &[u8],
        ) -> crate::refusal::AppleResult<Self> {
            crate::vits::VoiceEngine::from_resident(device.metal(), metadata, constants)
                .map(|engine| Self::Voice(Box::new(engine)))
                .map_err(Into::into)
        }

        /// **Cuts the engine of a resident vision tower** (ADR-0016 amendments of 2026-11-01 and 2026-12-23): its
        /// matrices are read from the weights span and its vectors from the constants, each `(offset, length)` in the
        /// sealed arena. `policy_exact` are the workspace's policy and whether the operator asked the exact products.
        pub(crate) fn cut_vision(
            device: &PlatformDevice,
            metadata: &tenta_execution_artifact::ResidentMetadata,
            [weights, constants]: [(usize, usize); 2],
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            policy_exact: (&tenta_device::plugin::repr::WorkspacePolicyRepr, bool),
            account: (u64, u64),
        ) -> crate::refusal::AppleResult<Self> {
            if arena.stream().is_some() {
                return Err(crate::refusal::AppleRefusal::StreamedEngine(
                    crate::refusal::STREAMED_TOWER,
                ));
            }
            let bytes = |(offset, length): (usize, usize)| {
                arena
                    .bytes(offset as u64, length as u64)
                    .ok_or(crate::refusal::AppleRefusal::OutOfRange)
            };
            crate::vision::VisionTowerModel::from_resident(
                device.metal(),
                metadata,
                (bytes(weights)?, bytes(constants)?),
                (arena.resident().metal(), (weights.0, constants.0)),
                policy_exact,
                account,
            )
            .map(|engine| Self::Vision(Box::new(engine)))
        }

        /// **Cuts VoxCPM2's engine** (schedule class 6, ADR-0071): its shape and planes read off the resident metadata,
        /// its weights the sealed arena read in place, its seat ids and pool `seats`'.
        pub(crate) fn cut_patches(
            device: &PlatformDevice,
            metadata: &tenta_execution_artifact::ResidentMetadata,
            weights_base: usize,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            seats: crate::placement::SeatPlan,
        ) -> crate::refusal::AppleResult<Self> {
            if arena.stream().is_some() {
                return Err(crate::refusal::AppleRefusal::StreamedEngine(
                    crate::refusal::STREAMED_PATCHES,
                ));
            }
            crate::voxcpm2::VoxEngine::of_resident(
                device.metal(),
                metadata,
                weights_base,
                arena.resident().metal(),
                seats,
            )
            .map(|engine| Self::Patches(Box::new(engine)))
        }

        /// **Cuts NemoChonk Nano's engine** (schedule class 7): its weights and constants spans, at `bases`, are read in
        /// place from the sealed arena, its seat ids are `seats`'; `asked` is what the plan asks of it.
        pub(crate) fn cut_nano(
            device: &PlatformDevice,
            geometry: &[tenta_execution_artifact::NanoRowGeometry],
            metadata: &tenta_execution_artifact::ResidentMetadata,
            bases: (usize, usize),
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            seats: crate::placement::SeatPlan,
            asked: crate::nano_price::NanoAsked,
        ) -> crate::refusal::AppleResult<Self> {
            if arena.stream().is_some() {
                return Err(crate::refusal::AppleRefusal::StreamedEngine(
                    crate::refusal::STREAMED_NANO,
                ));
            }
            crate::nano::NanoEngine::of_resident(
                device.metal(),
                geometry,
                metadata,
                bases,
                arena.resident().metal(),
                seats,
                asked,
            )
            .map(|engine| Self::Nano(Box::new(engine)))
        }

        /// Cuts the post-norm encoder (kind 15) from its planes, read in place from the arena's weights span at
        /// `weights`, and its vectors copied out of `constants` ([`crate::post_norm::PostNormEngine::from_resident`]).
        pub(crate) fn cut_post_norm(
            device: &PlatformDevice,
            metadata: &tenta_execution_artifact::ResidentMetadata,
            weights: (usize, usize),
            constants: &[u8],
            seats_window: (usize, usize),
            account: (u64, u64),
        ) -> crate::refusal::AppleResult<Self> {
            let (seats, window) = seats_window;
            let pass_rows = tenta_execution_artifact::post_norm_pass_rows(window);
            crate::post_norm::PostNormEngine::from_resident(
                device.metal(),
                metadata,
                weights,
                constants,
                (seats, window, pass_rows),
                account,
            )
            .map(|engine| Self::PostNorm(Box::new(engine)))
        }

        /// Cuts the engine for the model `metadata` describes, by its schedule class, over an arena
        /// whose weights span starts at `weights_base` and whose constants are `constants`: the
        /// seats, window and pool `seats` names.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn cut(
            device: &PlatformDevice,
            metadata: &tenta_execution_artifact::ResidentMetadata,
            constants: &[u8],
            weights_base: usize,
            constants_base: usize,
            seats: crate::placement::SeatPlan,
            streaming: Option<&tenta_pool_runtime::weights::WeightPlan>,
        ) -> crate::refusal::AppleResult<Self> {
            match metadata.schedule_class {
                crate::model_load::SPEECH_SCHEDULE_CLASS => {
                    if streaming.is_some_and(tenta_pool_runtime::weights::WeightPlan::streams) {
                        return Err(crate::refusal::AppleRefusal::StreamedEngine(
                            crate::refusal::STREAMED_SPEECH,
                        ));
                    }
                    crate::whisper::WhisperEngine::from_resident(
                        device.metal(),
                        metadata,
                        weights_base,
                        constants_base,
                        seats,
                    )
                    .map(|engine| Self::Speech(Box::new(engine)))
                    .map_err(Into::into)
                }
                DENSE_SCHEDULE_CLASS => crate::engine::DenseEngine::new(
                    device.metal(),
                    metadata,
                    constants,
                    weights_base,
                    seats,
                    streaming,
                )
                .map(|engine| Self::Dense(Box::new(engine))),
                // **Gemma 4's text decoder runs its program of the dense engine** (ADR-0016 amendment of 2026-12-02,
                // slice 7): its class is the mixed schedule's, its seats, pool and words the dense engine's
                tenta_schedule::mixed::SCHEDULE_MIXED
                    if metadata.gemma4.is_some() || metadata.muse_glimmer.is_some() =>
                {
                    crate::engine::DenseEngine::new(
                        device.metal(),
                        metadata,
                        constants,
                        weights_base,
                        seats,
                        streaming,
                    )
                    .map(|engine| Self::Dense(Box::new(engine)))
                }
                tenta_schedule::mixed::SCHEDULE_MIXED
                    if crate::encoder_layout::EncoderFamily::of(&crate::placement::shape_repr(
                        &metadata.shape,
                    ))
                    .is_some() =>
                {
                    crate::encoder::EncoderEngine::new(
                        device.metal(),
                        metadata,
                        constants,
                        weights_base,
                        seats,
                        streaming,
                    )
                    .map(|engine| Self::Encoder(Box::new(engine)))
                }
                tenta_schedule::mixed::SCHEDULE_MIXED => crate::hybrid::HybridEngine::new(
                    device.metal(),
                    metadata,
                    constants,
                    weights_base,
                    seats,
                    streaming,
                )
                .map(|engine| Self::Hybrid(Box::new(engine))),
                // **the routed-stream image runs the Metal Stream program** (TF-P02-140 phase 3, slice 5) over the hybrid
                // engine's seats, pool and records: what the program refuses is refused by name, then the cut
                tenta_execution_artifact::STREAM_SCHEDULE_CLASS => {
                    if streaming.is_some_and(tenta_pool_runtime::weights::WeightPlan::streams) {
                        return Err(crate::refusal::AppleRefusal::StreamedEngine(
                            crate::stream_program::STREAMED_STREAM_PROGRAM,
                        ));
                    }
                    if seats.cache != crate::placement::CacheKind::Half {
                        return Err(crate::refusal::AppleRefusal::PrecisionRefused(
                            crate::stream_program::STREAM_FP8_CACHE_REFUSED.to_owned(),
                        ));
                    }
                    // the sealed arena is the program's (its planes, then its vector arena as `constants`); both forms
                    // reach the cut: the Gated DeltaNet kernels read the form's value-head order (slice 3)
                    crate::hybrid::HybridEngine::new(
                        device.metal(),
                        metadata,
                        constants,
                        weights_base,
                        seats,
                        streaming,
                    )
                    .map(|engine| Self::Hybrid(Box::new(engine)))
                }
                other => Err(crate::refusal::AppleRefusal::NotComputed(format!(
                    "no Metal engine runs schedule class {other}"
                ))),
            }
        }

        /// **Keeps the host's side rows for the next step word** (ABI 78 group 50): the Metal Stream program's; every
        /// other engine reads none and refuses them.
        pub(crate) fn stage_side_rows(
            &mut self,
            rows: tenta_device::plugin::repr::StepSideRows,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Hybrid(engine) => engine.stage_side_rows(rows),
                _ => Err(crate::refusal::AppleRefusal::NotComputed(
                    "side rows staged for a model whose steps read none".to_owned(),
                )),
            }
        }

        /// **A lone decode row's order from the load's plan** (`lone-decode-row`, role 23): the dense engine runs a pass of
        /// one decode row's `Q4_0` and MLX affine products in that row's own order (ADR-0050 amendments of 2026-12-05 and
        /// 2026-12-07), and the hybrid engine's Stream program its MLX affine products (amendment of 2026-12-10); every
        /// other engine runs no product it would change (NemoChonk Nano's rows have one order, `crate::nano`).
        pub(crate) fn set_lone_decode_row(&mut self, on: bool) {
            match self {
                Self::Dense(engine) => engine.set_lone_decode_row(on),
                Self::Hybrid(engine) => engine.set_lone_decode_row(on),
                _ => {}
            }
        }

        /// **The operands of the Stream program's prompt expert products** from the load's plan: `f32` where the operator
        /// asked the exact prompt (`--prompt-precision exact`), bf16 otherwise; every other engine runs no such product.
        pub(crate) fn set_prompt_exact(&mut self, exact: bool) {
            if let Self::Hybrid(engine) = self {
                engine.set_expert_operands(if exact {
                    crate::kernels::ExpertOperands::Exact
                } else {
                    crate::kernels::ExpertOperands::Bf16
                });
            }
        }

        /// Whether the engine runs the W8A8 prompt product, or Muse Glimmer's per-token INT8 road (within its kind the
        /// plan's `int8`).
        pub(crate) fn prompt_int8_runs(&self) -> bool {
            match self {
                Self::Dense(engine) => engine.prompt_int8_runs() || engine.token_int8_runs(),
                Self::Hybrid(engine) => engine.prompt_int8_runs(),
                _ => false,
            }
        }

        /// **Muse Glimmer's per-token INT8 road from the load's plan** (ADR-0050 amendment of 2026-12-19): the dense
        /// engine's, its planes admitted from the sealed `arena`; off is no change on any engine.
        ///
        /// # Errors
        ///
        /// [`crate::refusal::AppleRefusal::PrecisionRefused`] naming why the engine cannot run it, nothing changed.
        pub(crate) fn set_token_int8(
            &mut self,
            on: bool,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => engine.set_token_int8(on, &view_of(arena)?),
                _ if !on => Ok(()),
                _ => Err(crate::refusal::AppleRefusal::PrecisionRefused(
                    "the per-token INT8 road is the dense engine's (Muse Glimmer)".to_owned(),
                )),
            }
        }

        /// **Lays the per-token INT8 road's planes in the order its products read fastest**, once the engine is cut
        /// (`DenseEngine::lay_token_int8`); nothing on another engine or where the road does not run.
        pub(crate) fn lay_token_int8(
            &mut self,
            arena: &mut tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) if engine.token_int8_runs() => {
                    engine.lay_token_int8(arena.resident_mut().bytes_mut())
                }
                _ => Ok(()),
            }
        }

        /// Group 22 belongs to the device. NemoChonk Nano verifies on every seat where its passes run on the device alone,
        /// and none under the exact plan, whose recurrence stores every row it runs.
        /// Engines that do not size lanes keep the role absent.
        pub(crate) fn verify_lanes(&self) -> Option<u64> {
            match self {
                Self::Hybrid(engine) if engine.runs_stream_program() => {
                    Some(engine.seat_count() as u64)
                }
                Self::Nano(engine) if engine.prompts_on_units() => {
                    Some(engine.pool().seats() as u64)
                }
                Self::Nano(_) => Some(0),
                _ => None,
            }
        }

        /// **The prompt product the engine runs**, as its effective plan answers it.
        pub(crate) fn prompt_product(&self) -> crate::precision::PromptProduct {
            if self.prompt_int8_runs() {
                crate::precision::PromptProduct::Int8
            } else {
                match self {
                    Self::Hybrid(engine) => match engine.prompt_expert_operands() {
                        Some(crate::kernels::ExpertOperands::Bf16) => {
                            crate::precision::PromptProduct::Bf16
                        }
                        _ => crate::precision::PromptProduct::Native,
                    },
                    Self::Nano(engine) if engine.prompts_on_units() => {
                        crate::precision::PromptProduct::Units {
                            codes: engine.decodes_over_codes(),
                        }
                    }
                    _ => crate::precision::PromptProduct::Native,
                }
            }
        }

        /// # Errors
        ///
        /// [`crate::refusal::AppleRefusal::PrecisionRefused`] naming why.
        pub(crate) fn set_prompt_int8(&mut self, on: bool) -> crate::refusal::AppleResult<()> {
            let other = match self {
                Self::Dense(engine) => return engine.set_prompt_int8(on),
                Self::Hybrid(engine) => return engine.set_prompt_int8(on),
                Self::Encoder(_) => "encoder",
                Self::Speech(_) => "speech",
                Self::Voice(_) => "voice",
                Self::Patches(_) => "speech-patches",
                Self::Nano(_) => "NemoChonk Nano",
                Self::Vision(_) => "vision tower",
                Self::PostNorm(_) => "post-norm encoder",
            };
            if on {
                return Err(crate::refusal::AppleRefusal::PrecisionRefused(format!(
                    "the W8A8 prompt product (--prompt-precision w8a8) is the dense and hybrid \
                     decoders' prompt pass; the Metal {other} engine computes none"
                )));
            }
            Ok(())
        }

        /// One step of `seat` from position `first`: its last position's logits, its greedy pick
        /// computed on the device by the dense and the hybrid engine, or (`Pick::Nothing`) no answer.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn step_from(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            seat: usize,
            first: usize,
            tokens: &[u32],
            chunk: usize,
            pick: super::Pick,
        ) -> crate::refusal::AppleResult<super::PassAnswers> {
            let view = view_of(arena)?;
            match self {
                Self::Dense(engine) => {
                    engine.step_from(device.metal(), &view, seat, first, tokens, chunk, pick)
                }
                Self::Hybrid(engine) => {
                    engine.step_from(device.metal(), &view, seat, first, tokens, chunk, pick)
                }
                Self::Speech(engine) => engine
                    .step_from(device.metal(), view.resident, seat, first, tokens)
                    .map(|row| {
                        let vocabulary = row.len();
                        super::PassAnswers::picked_on_the_host(&row, vocabulary, &[pick])
                    }),
                Self::Nano(engine) => {
                    let starts = crate::nano::Starts {
                        tokens,
                        images: None,
                    };
                    engine.step_from(device.metal(), view.resident, seat, first, starts, pick)
                }
                Self::Encoder(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "the Metal encoder does not compute generation",
                )),
                Self::Voice(_) | Self::Patches(_) | Self::Vision(_) | Self::PostNorm(_) => Err(
                    crate::refusal::AppleRefusal::NoEngine("a voice has no seat"),
                ),
            }
        }

        /// One step of `seat` from position `first`, its last position's logits written into
        /// `into` as little-endian `f32`s, exactly one vocabulary wide.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn step_into(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            seat: usize,
            first: usize,
            tokens: &[u32],
            chunk: usize,
            into: &mut [u8],
        ) -> crate::refusal::AppleResult<()> {
            let logits = self
                .step_from(
                    device,
                    arena,
                    seat,
                    first,
                    tokens,
                    chunk,
                    super::Pick::Logits,
                )?
                .into_rows();
            if logits.len() * 4 != into.len() {
                return Err(crate::refusal::AppleRefusal::MalformedStepPayload(
                    "output row width",
                ));
            }
            for (word, value) in into.as_chunks_mut::<4>().0.iter_mut().zip(logits) {
                *word = value.to_le_bytes();
            }
            Ok(())
        }

        pub(crate) fn admit_generation(&self) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Encoder(engine) if !engine.has_vocabulary_head() => {
                    Err(crate::refusal::AppleRefusal::NoEngine(
                        "this embedding schedule has no vocabulary head",
                    ))
                }
                Self::Encoder(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "the Metal encoder does not compute generation",
                )),
                // a speech seat has no logits: group 17's `step_rows`, `prefill_rows` and `execute` are `INVALID` before
                // any effect, and group 51's words step it (ADR-0013 amendment of 2026-12-17 on speech patches)
                Self::Patches(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "a speech model's seat has no logits: group 51's words step it",
                )),
                _ => Ok(()),
            }
        }

        /// The longest input the engine takes: an encoder's window where its long inputs run as several passes
        /// (`EncoderFamily::passes_long_inputs`), its pass elsewhere; a post-norm encoder's window.
        pub(crate) fn encode_window(&self) -> usize {
            match self {
                Self::Encoder(engine) => engine.longest_input(),
                Self::PostNorm(engine) => engine.window(),
                _ => 0,
            }
        }

        pub(crate) fn hidden(&self) -> crate::refusal::AppleResult<usize> {
            match self {
                Self::Encoder(engine) => Ok(engine.hidden()),
                Self::PostNorm(engine) => Ok(engine.shape().hidden),
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this Metal decoder has no encode path",
                )),
            }
        }

        pub(crate) fn check_encode(
            &self,
            seat: usize,
            tokens: &[u32],
            output: u32,
            selected: &[u32],
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Encoder(engine) => engine.check_encode(seat, tokens, output, selected),
                Self::PostNorm(engine) => engine.check_encode(seat, tokens, output, selected),
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this Metal decoder has no encode path",
                )),
            }
        }

        pub(crate) fn encode(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            seat: usize,
            tokens: &[u32],
            output: u32,
            selected: &[u32],
        ) -> crate::refusal::AppleResult<Vec<f32>> {
            match self {
                Self::Encoder(engine) => engine.encode(
                    device.metal(),
                    &view_of(arena)?,
                    seat,
                    tokens,
                    output,
                    selected,
                ),
                Self::PostNorm(engine) => {
                    if !selected.is_empty() {
                        return Err(crate::refusal::AppleRefusal::MalformedStepPayload(
                            "post-norm encoder input or output",
                        ));
                    }
                    let mut answers = engine.encode(
                        device.metal(),
                        view_of(arena)?.resident,
                        seat,
                        &[tokens],
                        output,
                    )?;
                    answers
                        .pop()
                        .ok_or(crate::refusal::AppleRefusal::OutOfRange)
                }
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this Metal decoder has no encode path",
                )),
            }
        }

        /// Whether this engine answers the first position's hidden row (ABI 68): the post-norm encoder alone.
        pub(crate) const fn lays_out_first(&self) -> bool {
            matches!(self, Self::PostNorm(_))
        }

        /// The positions the inputs of one packed call may hold together on an engine whose load's window is
        /// `window`: an encoder's pass within it, a post-norm encoder's pass (more than its window).
        pub(crate) fn pack_rows(&self, window: usize) -> usize {
            match self {
                Self::PostNorm(engine) => engine.pass_rows(),
                Self::Encoder(engine) => engine.pass_rows().min(window),
                _ => 0,
            }
        }

        /// Whether an input of `length` tokens may share a packed pass on this engine.
        pub(crate) fn packs(&self, length: usize) -> bool {
            match self {
                Self::Encoder(engine) => engine.can_pack() && engine.packs(length),
                Self::PostNorm(engine) => length <= engine.window(),
                _ => false,
            }
        }

        pub(crate) fn encode_packed(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            seat: usize,
            inputs: &[&[u32]],
            output: u32,
            selected: &[&[u32]],
        ) -> crate::refusal::AppleResult<Vec<Vec<f32>>> {
            match self {
                Self::Encoder(engine) => engine.encode_packed(
                    device.metal(),
                    &view_of(arena)?,
                    seat,
                    inputs,
                    (output, selected),
                ),
                Self::PostNorm(engine) => {
                    if selected.iter().any(|ids| !ids.is_empty()) {
                        return Err(crate::refusal::AppleRefusal::MalformedStepPayload(
                            "post-norm encoder input or output",
                        ));
                    }
                    engine.encode(
                        device.metal(),
                        view_of(arena)?.resident,
                        seat,
                        inputs,
                        output,
                    )
                }
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this Metal decoder has no encode path",
                )),
            }
        }

        /// The vocabulary one logits row covers.
        pub(crate) fn vocabulary(&self) -> usize {
            match self {
                Self::Dense(engine) => engine.vocabulary(),
                Self::Hybrid(engine) => engine.vocabulary(),
                Self::Encoder(engine) => engine.vocabulary(),
                Self::Speech(engine) => engine.vocabulary(),
                Self::Nano(engine) => engine.vocabulary(),
                Self::Voice(_) | Self::Patches(_) | Self::Vision(_) | Self::PostNorm(_) => 0,
            }
        }

        /// **What the resident voice is** (group 34); a model that is no voice answers a refusal.
        pub(crate) fn voice_facts(
            &self,
        ) -> crate::refusal::AppleResult<crate::model_load::VoiceFacts> {
            match self {
                Self::Voice(engine) => Ok(*engine.facts()),
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this model is not a voice",
                )),
            }
        }

        /// **Synthesises one request** (group 34) into `out`: the samples written.
        pub(crate) fn synthesize_voice(
            &mut self,
            device: &PlatformDevice,
            ids: &[u32],
            scales: [f32; 3],
            seed: u64,
            out: &mut [f32],
        ) -> crate::refusal::AppleResult<usize> {
            match self {
                Self::Voice(engine) => engine
                    .synthesize(device.metal(), ids, scales, seed, out)
                    .map_err(Into::into),
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this model is not a voice",
                )),
            }
        }

        /// **The card's one job table and its copy queue** (the engine's seat pool's, `crate::pool_copies`); `None` for
        /// an engine with no paged seat pool.
        pub(crate) fn pool_jobs_mut(&mut self) -> Option<&mut crate::pool_copies::PoolJobs> {
            use crate::pool_view::ArenaHost;
            match self {
                Self::Dense(engine) => Some(engine.pool_mut().jobs_mut()),
                Self::Hybrid(engine) => Some(engine.pool_mut().jobs_mut()),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Vision(_)
                | Self::PostNorm(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_) => None,
            }
        }

        /// **Every spill job that landed committed** (`crate::pool_spill::settle`, what every word of the model runs on a
        /// pool with a disk store); nothing for an engine with no paged seat pool.
        pub(crate) fn settle_spill_jobs(
            &mut self,
            device: &PlatformDevice,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => crate::pool_spill::settle(&mut **engine, device.metal()),
                Self::Hybrid(engine) => crate::pool_spill::settle(&mut **engine, device.metal()),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Vision(_)
                | Self::PostNorm(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_) => Ok(()),
            }
        }

        /// **The pool's key/value disk store for the placement report** (`store_blocks`, `store_free`, `leaving`): zeros
        /// for an engine with no store.
        pub(crate) fn store_figures(&self) -> (u64, u64, u64) {
            match self {
                Self::Dense(engine) => engine.seats().store_figures(),
                Self::Hybrid(engine) => engine.seat_pool().store_figures(),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Vision(_)
                | Self::PostNorm(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_) => (0, 0, 0),
            }
        }

        /// **The refusal of a seat with a block on the key/value disk tier** (such a seat moves as no image:
        /// [`crate::seats::on_disk`], `INVALID` by name); `None` for a seat all on the device and an engine with no
        /// store.
        pub(crate) fn seat_on_disk(&self, seat: usize) -> Option<crate::refusal::AppleRefusal> {
            let pool = match self {
                Self::Dense(engine) => engine.seats(),
                Self::Hybrid(engine) => engine.seat_pool(),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Vision(_)
                | Self::PostNorm(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_) => {
                    return None;
                }
            };
            pool.body_on_disk(seat).then(|| crate::seats::on_disk(seat))
        }

        /// **Gives the engine's pool the key/value disk tier** (role 21, ADR-0069 B3: `crate::pool_spill::attach_disk_store`
        /// at pool set-up, before any seat maps a block), `rows` the widest step's positions. Refused by name for an
        /// engine with no paged seat pool.
        pub(crate) fn attach_disk_store(
            &mut self,
            device: &PlatformDevice,
            directory: &std::path::Path,
            disk_bytes: u64,
            sealed: bool,
            rows: usize,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                // a pool whose seats rewind holds the tier too (ADR-0069's amendment of 2026-11-25): its steps ask the
                // shared write word before each pass (`crate::pool_spill::write_ready`)
                Self::Dense(engine) => {
                    crate::pool_spill::attach_disk_store(
                        &mut **engine,
                        directory,
                        disk_bytes,
                        sealed,
                        rows,
                    )?;
                    engine.cut_stream_window(device.metal(), rows)
                }
                Self::Hybrid(engine) => {
                    engine.refuse_for_stream("the key/value disk tier")?;
                    crate::pool_spill::attach_disk_store(
                        &mut **engine,
                        directory,
                        disk_bytes,
                        sealed,
                        rows,
                    )?;
                    engine.cut_stream_window(device.metal(), rows)
                }
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Vision(_)
                | Self::PostNorm(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_) => Err(crate::refusal::AppleRefusal::PrecisionRefused(
                    "the key/value disk tier is a paged seat pool's: this engine holds none"
                        .to_owned(),
                )),
            }
        }

        /// **The speech-patches engine** (ABI 87 group 51), or the refusal of a model that is none.
        fn patches_mut(&mut self) -> crate::refusal::AppleResult<&mut crate::voxcpm2::VoxEngine> {
            match self {
                Self::Patches(engine) => Ok(engine),
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this model speaks no patches",
                )),
            }
        }

        /// **What the resident speech model is** (`get_speech_patches`, group 51).
        pub(crate) fn speech_patches_info(
            &self,
        ) -> crate::refusal::AppleResult<tenta_device::plugin::repr::SpeechPatchesInfoRepr>
        {
            match self {
                Self::Patches(engine) => engine.speech_info(),
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this model speaks no patches",
                )),
            }
        }

        /// **A reference's latent patches** (`encode_reference`, group 51), frame-major, read over `arena`.
        pub(crate) fn encode_reference(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            samples: &[f32],
        ) -> crate::refusal::AppleResult<Vec<f32>> {
            self.patches_mut()?
                .encode_reference(device.metal(), arena.resident().metal(), samples)
                .map_err(Into::into)
        }

        /// **Each row's prompt in one packed pass** (`prefill_speech`, group 51, ABI 88), read over `arena`: each row
        /// answered on its own; an error is a device failure after the rows began.
        pub(crate) fn prefill_speech(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            rows: &[tenta_device::plugin::repr::SpeechPrefillRow],
        ) -> crate::refusal::AppleResult<Vec<tenta_device::plugin::repr::SpeechPrefillAnswerRepr>>
        {
            self.patches_mut()?
                .prefill_words(device.metal(), arena.resident().metal(), rows)
        }

        /// **One round of seats' next patches** (`step_speech_rows`, group 51), read over `arena`: each row answered
        /// on its own; an error is a device failure after the rows began.
        pub(crate) fn step_speech_rows(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            rows: &[tenta_device::plugin::repr::SpeechStepRow],
            destinations: &mut [&mut [f32]],
        ) -> crate::refusal::AppleResult<Vec<tenta_device::plugin::repr::SpeechStepAnswerRepr>>
        {
            self.patches_mut()?.step_words(
                device.metal(),
                arena.resident().metal(),
                rows,
                destinations,
            )
        }

        /// The seats the engine was cut for.
        pub(crate) fn seat_count(&self) -> usize {
            match self {
                Self::Dense(engine) => engine.seats().seats(),
                Self::Hybrid(engine) => engine.seat_pool().seats(),
                Self::Encoder(engine) => engine.seat_pool().seats(),
                Self::PostNorm(engine) => engine.seat_pool().seats(),
                Self::Speech(engine) => engine.seat_count(),
                Self::Vision(engine) => engine.seat_count(),
                Self::Patches(engine) => engine.seat_count(),
                Self::Nano(engine) => engine.pool().seats(),
                Self::Voice(_) => 0,
            }
        }

        /// **One seat's figures and its pool's** (groups 15 and 16).
        /// **Refits a text engine's block limit to its account's reach now** (`OneBudget(P)`); nothing for any other engine.
        pub(crate) fn refit_budget(&mut self) {
            match self {
                Self::Dense(engine) => engine.refit_budget(),
                Self::Hybrid(engine) => engine.refit_budget(),
                _ => {}
            }
        }

        /// **Cuts a text engine's caches down past its live blocks** where another workspace of the device can use the
        /// bytes (the memory plan's A12); nothing for any other engine.
        /// Answers the blocks it moved below the cut, `(from, to)`: every prefix handle naming one is renumbered by the
        /// caller.
        pub(crate) fn trim_released(
            &mut self,
            device: &PlatformDevice,
        ) -> crate::refusal::AppleResult<Vec<(u32, u32)>> {
            match self {
                Self::Dense(engine) => engine.trim_released(device.metal()),
                Self::Hybrid(engine) => engine.trim_released(device.metal()),
                _ => Ok(Vec::new()),
            }
        }

        pub(crate) fn seat_figures(
            &self,
            seat: usize,
        ) -> crate::refusal::AppleResult<crate::placement::SeatFigures> {
            match self {
                Self::Dense(engine) => engine.seat_figures(seat),
                Self::Hybrid(engine) => engine.seat_figures(seat),
                Self::Encoder(engine) => engine.seat_figures(seat),
                Self::PostNorm(engine) => engine.seat_figures(seat),
                Self::Speech(engine) => engine.seat_figures(seat),
                Self::Vision(engine) => engine.seat_figures(seat),
                Self::Patches(engine) => engine.seat_figures(seat),
                Self::Nano(engine) => engine.seat_figures(seat),
                Self::Voice(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "a voice has no seat",
                )),
            }
        }

        /// What a seat of this engine's model holds for a cross region (ABI 31 group 32); a model
        /// that needs none answers zeros.
        pub(crate) fn cross_region(&self) -> tenta_device::plugin::repr::CrossRegionRepr {
            match self {
                Self::Speech(engine) => engine.cross_region(),
                Self::Vision(engine) => engine.cross_region(),
                Self::Dense(_)
                | Self::Hybrid(_)
                | Self::Encoder(_)
                | Self::PostNorm(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_) => tenta_device::plugin::repr::CrossRegionRepr::NONE,
            }
        }

        /// Runs the encoder on one window into `seat`'s cross region: a mel window through the
        /// speech encoder, an image window through the vision tower.
        pub(crate) fn encode_features(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            seat: usize,
            window: &tenta_device::plugin::repr::FeatureWindowInput<'_>,
        ) -> crate::refusal::AppleResult<usize> {
            let view = view_of(arena)?;
            match self {
                Self::Speech(engine) => {
                    if window.flags != 0 {
                        return Err(crate::refusal::AppleRefusal::NotComputed(
                            "the speech encoder takes mel windows only: an image window is refused"
                                .to_owned(),
                        ));
                    }
                    engine.encode_features(
                        device.metal(),
                        view.resident,
                        seat,
                        window.bins as usize,
                        window.frames as usize,
                        window.values,
                    )
                }
                Self::Vision(engine) => {
                    engine.encode_features(device.metal(), view.resident, seat, window)
                }
                Self::Dense(_)
                | Self::Hybrid(_)
                | Self::Encoder(_)
                | Self::PostNorm(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this model has no speech encoder",
                )),
            }
        }

        /// The half rows a tower seat holds, as bytes (a test reads what the words left).
        #[cfg(all(
            test,
            feature = "apple-gpu",
            any(target_os = "macos", target_os = "ios"),
            target_arch = "aarch64"
        ))]
        pub(crate) fn tower_rows(&self, seat: usize) -> Option<Vec<u8>> {
            match self {
                Self::Vision(engine) => engine.held_rows(seat).map(|(region, rows)| {
                    let width = engine.cross_region().row_width as usize * 2;
                    region
                        .as_bytes()
                        .get(..rows * width)
                        .unwrap_or_default()
                        .to_vec()
                }),
                _ => None,
            }
        }

        /// **The image side of a text model** (ABI 38): what a prompt call takes of its tower seat.
        /// The hidden width, and the token a prompt writes for a row, of a hybrid model whose vocabulary holds that
        /// token, or of NemoChonk Nano.
        pub(crate) fn image_side(&self) -> Option<(usize, u32)> {
            use tenta_schedule::image_rows::{NEMOCHONK_IMAGE_PAD_TOKEN, QWEN35_IMAGE_PAD_TOKEN};
            match self {
                Self::Hybrid(engine) if (QWEN35_IMAGE_PAD_TOKEN as usize) < engine.vocabulary() => {
                    Some((engine.hidden_width(), QWEN35_IMAGE_PAD_TOKEN))
                }
                Self::Nano(_) => Some((crate::nano_price::MODEL_WIDTH, NEMOCHONK_IMAGE_PAD_TOKEN)),
                _ => None,
            }
        }

        /// **Whether an image row goes through any pass a text row does**, so a prompt that carries some is cut into
        /// passes as one that carries none.
        pub(crate) const fn images_ride_any_pass(&self) -> bool {
            matches!(self, Self::Nano(_))
        }

        /// What `seat`'s prompt has taken of its tower seat's rows.
        pub(crate) fn image_cursor(&self, seat: usize) -> tenta_schedule::image_rows::ImageCursor {
            match self {
                Self::Hybrid(engine) => engine.image_cursor(seat),
                Self::Nano(engine) => engine.image_cursor(seat),
                _ => tenta_schedule::image_rows::ImageCursor::default(),
            }
        }

        /// A tower's row width and seats, `None` for a model that is not a vision tower.
        pub(crate) fn tower_facts(&self) -> Option<(usize, usize)> {
            match self {
                Self::Vision(engine) => Some((engine.row_width(), engine.seat_count())),
                _ => None,
            }
        }

        /// The rows `seat` of a tower holds and those of each window, `None` for a model that is not a tower.
        pub(crate) fn tower_windows(
            &self,
            seat: usize,
        ) -> Option<(usize, Vec<tenta_schedule::image_rows::WindowGrid>)> {
            match self {
                Self::Vision(engine) => Some((engine.rows_held(seat), engine.windows(seat))),
                _ => None,
            }
        }

        /// A copy of the half rows `start..start + count` of a tower seat.
        pub(crate) fn tower_row_bytes(
            &self,
            seat: usize,
            start: usize,
            count: usize,
        ) -> Option<Vec<u8>> {
            match self {
                Self::Vision(engine) => engine.row_bytes(seat, start, count).map(<[u8]>::to_vec),
                _ => None,
            }
        }

        /// Whether any seat of a tower holds rows.
        pub(crate) fn tower_busy(&self) -> bool {
            match self {
                Self::Vision(engine) => {
                    (0..engine.seat_count()).any(|seat| engine.rows_held(seat) > 0)
                }
                _ => false,
            }
        }

        /// [`Self::step_into`] with the image rows of a prompt call.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn step_into_images(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            seat: usize,
            first: usize,
            tokens: &[u32],
            chunk: usize,
            into: &mut [u8],
            images: &super::ImageCall<'_>,
        ) -> crate::refusal::AppleResult<()> {
            let logits = self
                .step_from_images(
                    device,
                    arena,
                    seat,
                    first,
                    tokens,
                    chunk,
                    images,
                    super::Pick::Logits,
                )?
                .into_rows();
            if logits.len() * 4 != into.len() {
                return Err(crate::refusal::AppleRefusal::MalformedStepPayload(
                    "output row width",
                ));
            }
            for (word, value) in into.as_chunks_mut::<4>().0.iter_mut().zip(logits) {
                *word = value.to_le_bytes();
            }
            Ok(())
        }

        /// [`Self::step_from`] with the image rows of a prompt call (a hybrid model or NemoChonk Nano).
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn step_from_images(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            seat: usize,
            first: usize,
            tokens: &[u32],
            chunk: usize,
            images: &super::ImageCall<'_>,
            pick: super::Pick,
        ) -> crate::refusal::AppleResult<super::PassAnswers> {
            let view = view_of(arena)?;
            match self {
                Self::Hybrid(engine) => engine.step_from_images(
                    device.metal(),
                    &view,
                    seat,
                    first,
                    tokens,
                    chunk,
                    Some(images),
                    pick,
                ),
                Self::Nano(engine) => {
                    let starts = crate::nano::Starts {
                        tokens,
                        images: Some(images),
                    };
                    engine.step_from(device.metal(), view.resident, seat, first, starts, pick)
                }
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this model takes no image rows",
                )),
            }
        }

        /// Releases `seat`'s cross region; a seat of a model with none is untouched.
        pub(crate) fn drop_cross(&mut self, seat: usize) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Speech(engine) => {
                    engine.pool().admit(seat)?;
                    engine.drop_cross(seat);
                    engine.pool_mut().truncate(seat, 0).map(|_| ())
                }
                Self::Vision(engine) => engine.drop_cross(seat),
                Self::Dense(_)
                | Self::Hybrid(_)
                | Self::Encoder(_)
                | Self::PostNorm(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_) => Ok(()),
            }
        }

        /// **Prefix blocks shared between seats** (ABI 26 group 28, ADR-0052): the dense engine's
        /// pool shares, and so does the hybrid engine's with a snapshot page beside the blocks
        /// (ADR-0053); the encoder's empty seats do not.
        pub(crate) fn shares_prefixes(&self) -> bool {
            matches!(self, Self::Dense(_) | Self::Hybrid(_))
        }

        /// Whether a prefix handle may hold blocks of a seat. Those of NemoChonk Nano's go no further: its seats give no image,
        /// so [`Self::shares_prefixes`] leaves it out.
        pub(crate) fn gives_handles(&self) -> bool {
            self.shares_prefixes() || matches!(self, Self::Nano(_))
        }

        /// Whether the seats fold a recurrence, so a shared prefix needs a snapshot page.
        pub(crate) fn folds_recurrence(&self) -> bool {
            matches!(self, Self::Hybrid(_) | Self::Nano(_))
        }

        /// The positions a snapshot stands on a multiple of (`SnapshotStoreRepr::grid_positions`): whole blocks and no more, for
        /// a hybrid engine's passes are the host's chunks, and NemoChonk Nano's own grid.
        pub(crate) fn snapshot_grid(&self) -> u64 {
            match self {
                Self::Nano(_) => tenta_schedule::nemochonk::SNAPSHOT_GRID,
                _ => crate::placement::METAL_BLOCK_POSITIONS,
            }
        }

        /// Whether there is a state of `seat` at `positions`: where it stands, or where a pass of NemoChonk Nano's kept one.
        pub(crate) fn gives_snapshot(&self, seat: usize, positions: u64) -> bool {
            match self {
                Self::Nano(engine) => {
                    usize::try_from(positions).is_ok_and(|at| engine.gives_snapshot(seat, at))
                }
                _ => { self.seat_figures(seat) }.is_ok_and(|own| own.held_positions == positions),
            }
        }

        /// Whether a snapshot may stand inside a pass (`SnapshotStoreRepr::FLAG_IN_PASS_SNAPSHOTS`).
        pub(crate) fn snapshots_in_pass(&self) -> bool {
            matches!(self, Self::Nano(engine) if engine.snapshots_in_pass())
        }

        /// Says whether the host's store is on: an engine whose passes keep a snapshot keeps none without one.
        pub(crate) fn keep_snapshots(&mut self, on: bool) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Nano(engine) => engine.keep_snapshots(on),
                _ => Ok(()),
            }
        }

        /// The state of `seat` that a pass kept at `positions`, handed over with the record it is charged as.
        pub(crate) fn take_kept_snapshot(
            &mut self,
            seat: usize,
            positions: usize,
        ) -> Option<PlatformBuffer> {
            let Self::Nano(engine) = self else {
                return None;
            };
            engine.take_kept(seat, positions).map(PlatformBuffer)
        }

        /// Whether this load promises that a prompt cut at any multiple of the snapshot grid answers
        /// the uncut prompt's bits (ABI 63, `crate::hybrid::promises_standing_cuts`).
        pub(crate) fn standing_cut_exact(&self, pass: usize) -> bool {
            match self {
                Self::Hybrid(engine) => engine.standing_cut_exact(pass),
                Self::Nano(engine) => engine.standing_cut_exact(),
                _ => false,
            }
        }

        /// The bytes of one snapshot page: zero where the seats rewind.
        pub(crate) fn snapshot_page_bytes(&self) -> usize {
            match self {
                Self::Hybrid(engine) => engine.snapshot_page_bytes(),
                Self::Nano(_) => crate::nano::NanoEngine::snapshot_page_bytes(),
                Self::Dense(_)
                | Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => 0,
            }
        }

        /// **The bytes a snapshot page is charged as a record of the pool's budget**
        /// (`OneBudget(P)`, the memory plan's S5: on unified memory the records are the only snapshot
        /// store), or `None` where the pool has no budget and the host's store holds the pages.
        pub(crate) fn snapshot_record_bytes(&self) -> Option<u64> {
            match self {
                Self::Hybrid(engine) => engine.snapshot_record_bytes(),
                Self::Nano(engine) => engine.snapshot_record_bytes(),
                _ => None,
            }
        }

        /// **Charges a snapshot page of `bytes` to the pool's budget**, making room first (spares,
        /// then a cut of the caches past their live blocks); refused when it does not fit.
        pub(crate) fn hold_snapshot_record(
            &mut self,
            device: &PlatformDevice,
            bytes: u64,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Hybrid(engine) => engine.hold_snapshot_record(device.metal(), bytes),
                Self::Nano(engine) => engine.hold_snapshot_record(device.metal(), bytes),
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this engine's seats hold no recurrent state",
                )),
            }
        }

        /// Gives a snapshot page's charge back to the pool's budget.
        pub(crate) fn release_snapshot_record(
            &mut self,
            bytes: u64,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Hybrid(engine) => engine.release_snapshot_record(bytes),
                Self::Nano(engine) => engine.release_snapshot_record(bytes),
                _ => Ok(()),
            }
        }

        /// The bytes the pool's budget has free now, under `OneBudget(P)`.
        pub(crate) fn budget_free_bytes(&self) -> Option<u64> {
            match self {
                Self::Hybrid(engine) => engine
                    .seat_pool()
                    .budget()
                    .map(crate::seats::PoolBudget::free),
                Self::Dense(engine) => engine.seats().budget().map(crate::seats::PoolBudget::free),
                Self::Nano(engine) => engine.pool().budget().map(crate::seats::PoolBudget::free),
                _ => None,
            }
        }

        /// Copies `seat`'s recurrent state and windows into a page.
        pub(crate) fn snapshot_state(
            &mut self,
            seat: usize,
        ) -> crate::refusal::AppleResult<Vec<u8>> {
            match self {
                Self::Hybrid(engine) => engine.snapshot_state(seat),
                Self::Nano(engine) => engine.snapshot_state(seat),
                Self::Dense(_)
                | Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this engine's seats hold no recurrent state",
                )),
            }
        }

        /// Maps a handle's blocks into the empty `seat` and puts the page into its state.
        pub(crate) fn attach_state(
            &mut self,
            device: &PlatformDevice,
            seat: usize,
            positions: usize,
            blocks: &[u32],
            page: &[u8],
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Hybrid(engine) => engine.attach_state(device.metal(), seat, blocks, page),
                Self::Nano(engine) => {
                    engine.attach_state(device.metal(), seat, positions, blocks, page)
                }
                Self::Dense(_)
                | Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this engine's seats hold no recurrent state",
                )),
            }
        }

        /// Takes a prefix handle's reference on `seat`'s first `positions` positions.
        pub(crate) fn share_prefix(
            &mut self,
            seat: usize,
            positions: usize,
        ) -> crate::refusal::AppleResult<Vec<u32>> {
            match self {
                Self::Dense(engine) => engine.seats_mut().share(seat, positions),
                Self::Hybrid(engine) => engine.share(seat, positions),
                Self::Nano(engine) => engine.share(seat, positions),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this engine shares no prefix blocks",
                )),
            }
        }

        /// Maps a handle's blocks as the beginning of the empty `seat`.
        pub(crate) fn adopt_prefix(
            &mut self,
            device: &PlatformDevice,
            seat: usize,
            positions: usize,
            blocks: &[u32],
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => {
                    engine.drop_cut_of(seat);
                    engine.seats_mut().adopt_at(seat, positions, blocks)?;
                    // The drafter never saw the adopted positions: its context starts after them.
                    let held = engine.seats().held(seat);
                    engine.dflash_make_rings_for(device.metal(), &[seat]);
                    engine.dflash_start_at(seat, held);
                    Ok(())
                }
                Self::Hybrid(_)
                | Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this engine shares no prefix blocks",
                )),
            }
        }

        /// Gives a handle's references back.
        pub(crate) fn unshare_prefix(
            &mut self,
            blocks: &[u32],
        ) -> crate::refusal::AppleResult<usize> {
            match self {
                Self::Dense(engine) => engine.seats_mut().unshare(blocks),
                Self::Hybrid(engine) => engine.unshare(blocks),
                Self::Nano(engine) => engine.unshare(blocks),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Ok(0),
            }
        }

        /// The blocks a handle, whose page is a record of `charged` bytes, and a seat are each the last holder of.
        pub(crate) fn prefix_holding(
            &self,
            blocks: &[u32],
            charged: u64,
            seat: usize,
        ) -> (usize, usize) {
            match self {
                Self::Dense(engine) => engine.seats().prefix_holding(blocks, seat),
                Self::Hybrid(engine) => engine.prefix_holding(blocks, seat),
                Self::Nano(engine) => engine.prefix_holding(blocks, charged, seat),
                Self::Encoder(engine) => (0, engine.seat_pool().held_blocks(seat)),
                Self::Speech(engine) => (0, engine.pool().held_blocks(seat)),
                Self::Voice(_) | Self::Patches(_) | Self::Vision(_) | Self::PostNorm(_) => (0, 0),
            }
        }

        /// **What a pool's blocks are, as a transfer image states it** (ABI 28 group 30).
        pub(crate) fn transfer_shape(
            &self,
        ) -> crate::refusal::AppleResult<crate::transfer_image::TransferShape> {
            match self {
                Self::Dense(engine) => engine.transfer_shape(),
                Self::Hybrid(engine) => engine.transfer_shape(),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this engine holds no prefix blocks",
                )),
            }
        }

        /// Reads the window at `offset` of the key/value part of a handle's image of `blocks`.
        pub(crate) fn read_prefix_kv(
            &self,
            blocks: &[u32],
            offset: usize,
            destination: &mut [u8],
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => engine.read_prefix_kv(blocks, offset, destination),
                Self::Hybrid(engine) => engine.read_prefix_kv(blocks, offset, destination),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this engine holds no prefix blocks",
                )),
            }
        }

        /// **A copy of a seat for a swap-out** (ADR-0055): a seat that rewinds is copied through
        /// `positions` (whole blocks) as key and value bytes; a seat that cannot rewind is copied
        /// whole with its snapshot page, only while it stands exactly at `positions`. `None` is a
        /// miss.
        pub(crate) fn park_seat(
            &mut self,
            seat: usize,
            positions: usize,
        ) -> crate::refusal::AppleResult<
            Option<(
                crate::transfer_image::ImageBytes,
                Option<crate::transfer_image::ImageBytes>,
            )>,
        > {
            match self {
                Self::Dense(engine) => {
                    // (ABI 80) a word that moves the seat gives up a prompt pass a cut left on it
                    engine.drop_cut_of(seat);
                    Ok(engine.park_kv(seat, positions)?.map(|kv| (kv, None)))
                }
                Self::Hybrid(engine) => Ok(engine
                    .park_state(seat, positions)?
                    .map(|(kv, page)| (kv, Some(page)))),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Ok(None),
            }
        }

        /// **Writes a transfer image into the empty `seat`**: fresh blocks of its own for `kv` and,
        /// for a seat that folds a recurrence, the snapshot `page` in its recurrent buffers.
        pub(crate) fn import_image(
            &mut self,
            device: &PlatformDevice,
            seat: usize,
            positions: usize,
            kv: &[u8],
            page: Option<&[u8]>,
        ) -> crate::refusal::AppleResult<()> {
            match (self, page) {
                (Self::Dense(engine), None) => {
                    engine.drop_cut_of(seat);
                    engine.import_kv(device.metal(), seat, positions, kv)
                }
                (Self::Hybrid(engine), Some(page)) => {
                    engine.import_state(device.metal(), seat, positions, kv, page)
                }
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this engine's image is not the one offered",
                )),
            }
        }

        // ---- seat images (ABI 49 group 43) ----------------------------------------------------

        /// Whether `seat` was taken (acquired, or used by a word that took it).
        pub(crate) fn seat_acquired(&self, seat: usize) -> bool {
            match self {
                Self::Dense(engine) => engine.seats().is_live(seat),
                Self::Hybrid(engine) => engine.seat_pool().is_live(seat),
                Self::Encoder(engine) => engine.seat_pool().is_live(seat),
                Self::PostNorm(engine) => engine.seat_pool().is_live(seat),
                Self::Speech(engine) => engine.pool().is_live(seat),
                Self::Vision(engine) => engine.pool().is_live(seat),
                Self::Patches(engine) => engine.pool().is_live(seat),
                Self::Nano(engine) => engine.pool().is_live(seat),
                Self::Voice(_) => false,
            }
        }

        /// Whether an import's `blocks` are still `seat`'s, mapped after its start and written by
        /// no pass: what each window of the import is written into.
        pub(crate) fn seat_import_holds(
            &self,
            seat: usize,
            (start, end): (usize, usize),
            blocks: &[u32],
        ) -> crate::refusal::AppleResult<bool> {
            match self {
                Self::Dense(engine) => engine.seat_import_holds(seat, start, end, blocks),
                Self::Hybrid(engine) => engine.seat_import_holds(seat, end, blocks),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Ok(false),
            }
        }

        /// **The physical blocks that hold `[start, end)` of `seat`**, or `None` where the engine
        /// gives no image of that range: a dense seat moves by block-aligned ranges, a hybrid seat
        /// only whole, and no other engine holds an image.
        pub(crate) fn seat_range_blocks(
            &self,
            seat: usize,
            start: usize,
            end: usize,
        ) -> crate::refusal::AppleResult<Option<Vec<u32>>> {
            match self {
                Self::Dense(engine) => engine.seat_range_blocks(seat, start, end),
                Self::Hybrid(engine) => engine.seat_range_blocks(seat, start, end),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Ok(None),
            }
        }

        /// Reads the window at `offset` of the body of `seat`'s image of `blocks`.
        pub(crate) fn read_seat_body(
            &mut self,
            seat: usize,
            blocks: &[u32],
            offset: usize,
            destination: &mut [u8],
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => engine.read_seat_body(blocks, offset, destination),
                Self::Hybrid(engine) => engine.read_seat_body(seat, blocks, offset, destination),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this engine holds no seat image",
                )),
            }
        }

        /// Writes `source` at `offset` of the body of `seat`'s image of `blocks`.
        pub(crate) fn write_seat_body(
            &mut self,
            seat: usize,
            blocks: &[u32],
            offset: usize,
            source: &[u8],
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => {
                    engine.drop_cut_of(seat);
                    engine.write_seat_body(blocks, offset, source)
                }
                Self::Hybrid(engine) => engine.write_seat_body(seat, blocks, offset, source),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this engine holds no seat image",
                )),
            }
        }

        /// Whether `seat` stands at exactly `start`, with nothing to commit, as an import needs.
        pub(crate) fn seat_stands_at(&self, seat: usize, start: usize) -> bool {
            match self {
                Self::Dense(engine) => engine.seat_stands_at(seat, start),
                Self::Hybrid(engine) => engine.seat_stands_at(seat, start),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => false,
            }
        }

        /// **Maps fresh blocks for `[start, end)` into `seat`**, standing at `start`: the blocks in
        /// order, or the pool's code with the seat as it was.
        pub(crate) fn begin_seat_import(
            &mut self,
            device: &PlatformDevice,
            seat: usize,
            (start, end): (usize, usize),
        ) -> crate::refusal::AppleResult<Result<Vec<u32>, u32>> {
            match self {
                Self::Dense(engine) => {
                    engine.drop_cut_of(seat);
                    engine.begin_seat_import(device.metal(), seat, start, end)
                }
                Self::Hybrid(engine) if start == 0 => {
                    engine.begin_seat_import(device.metal(), seat, end)
                }
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this engine imports no seat image of this range",
                )),
            }
        }

        /// **The seat stands at `end`** when an import's blocks are still its own; `false` with
        /// nothing changed otherwise.
        pub(crate) fn finish_seat_import(
            &mut self,
            device: &PlatformDevice,
            seat: usize,
            range: (usize, usize),
            blocks: &[u32],
        ) -> crate::refusal::AppleResult<bool> {
            match self {
                Self::Dense(engine) => {
                    engine.drop_cut_of(seat);
                    engine.finish_seat_import(device.metal(), seat, range, blocks)
                }
                Self::Hybrid(engine) => {
                    engine.finish_seat_import(device.metal(), seat, range.1, blocks)
                }
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Ok(false),
            }
        }

        /// Gives back what an import that will not complete mapped, where it is still the seat's.
        pub(crate) fn abandon_seat_import(
            &mut self,
            device: &PlatformDevice,
            seat: usize,
            range: (usize, usize),
            blocks: &[u32],
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => {
                    engine.drop_cut_of(seat);
                    engine.abandon_seat_import(seat, range, blocks)
                }
                Self::Hybrid(engine) => {
                    engine.abandon_seat_import(device.metal(), seat, range.1, blocks)
                }
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Ok(()),
            }
        }

        /// [`Self::admit_batch`] for an import's reach: the hybrid engine first gives back what it holds for nobody
        /// (retired seats' spare states, checkpoints and replay rows) where the pool is short beside it.
        ///
        /// The caches are cut for the reach first (ADR-0069 A2-3: the table hands out only the blocks they hold), so
        /// an import the budget can back reads as one that fits. **Answers whether it fits**: `false` is the import's
        /// room miss (a backing short of room, a pool that cannot hold the reach now); an error is the word's own (a
        /// refused copy of the growth, a torn pool: never a miss).
        pub(crate) fn admit_import(
            &mut self,
            device: &PlatformDevice,
            reaches: &[(usize, usize)],
        ) -> crate::refusal::AppleResult<bool> {
            // a backing short of room is the import's room miss; any other refusal (a torn pool, a lost device) is the
            // word's own
            let room_miss = |backed: crate::refusal::AppleResult<()>| match backed {
                Err(error)
                    if error.refusal_class()
                        != tenta_device::plugin::refusal::RefusalClass::Busy =>
                {
                    Err(error)
                }
                _ => Ok(()),
            };
            // an import lands in a seat that holds nothing: its step writes from position 0
            let writes: Vec<(usize, usize, usize)> = reaches
                .iter()
                .map(|&(seat, reach)| (seat, 0, reach))
                .collect();
            let admitted = match self {
                Self::Hybrid(engine) => {
                    room_miss(engine.back_import(device.metal(), &writes))?;
                    engine.admit_import(reaches)
                }
                Self::Dense(engine) => {
                    room_miss(crate::pool_view::back_for(
                        &mut **engine,
                        device.metal(),
                        &writes,
                    ))?;
                    engine.seats().admit_batch(reaches)
                }
                _ => self.admit_batch(reaches),
            };
            Ok(admitted.is_ok())
        }

        /// **Cuts the caches for every block `writes` (`(seat, first, reach)`) maps past what they hold** (ADR-0069
        /// A2-3, before [`Self::admit_batch`]), each step writing from its `first` position: nothing on an engine whose
        /// pool is cut at its size.
        pub(crate) fn back_batch(
            &mut self,
            device: &PlatformDevice,
            writes: &[(usize, usize, usize)],
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Hybrid(engine) => engine.back_seats(device.metal(), writes),
                Self::Dense(engine) => {
                    crate::pool_view::back_for(&mut **engine, device.metal(), writes)
                }
                _ => Ok(()),
            }
        }

        /// Admits the shared pool's capacity for every step before any seat moves.
        pub(crate) fn admit_batch(
            &self,
            reaches: &[(usize, usize)],
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => engine.seats().admit_batch(reaches),
                Self::Hybrid(engine) => engine.seat_pool().admit_batch(reaches),
                Self::Encoder(engine) => engine.seat_pool().admit_batch(reaches),
                Self::PostNorm(engine) => engine.seat_pool().admit_batch(reaches),
                Self::Speech(engine) => engine.pool().admit_batch(reaches),
                Self::Vision(engine) => engine.pool().admit_batch(reaches),
                Self::Nano(engine) => engine.admit_batch(reaches),
                Self::Voice(_) | Self::Patches(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "a voice has no seat",
                )),
            }
        }

        /// Whether `reaches` fit the seats' pool now, wait for room, or can never fit: what an import's miss is
        /// named by. An engine with no seats can never take one.
        pub(crate) fn batch_room(&self, reaches: &[(usize, usize)]) -> crate::placement::BatchRoom {
            match self {
                Self::Dense(engine) => engine.seats().batch_room(reaches),
                Self::Hybrid(engine) => engine.seat_pool().batch_room(reaches),
                Self::Encoder(engine) => engine.seat_pool().batch_room(reaches),
                Self::PostNorm(engine) => engine.seat_pool().batch_room(reaches),
                Self::Speech(engine) => engine.pool().batch_room(reaches),
                Self::Vision(engine) => engine.pool().batch_room(reaches),
                Self::Nano(engine) => engine.batch_room(reaches),
                Self::Voice(_) | Self::Patches(_) => crate::placement::BatchRoom::Never,
            }
        }

        /// **The figures an image of `image_blocks` blocks is judged by where it can never land**
        /// ([`crate::seats::SeatPool::import_fit`]): what a release does not return of the pool's budget is one ring
        /// of an attached drafter and, on the hybrid engine, one set of recurrent buffers. An engine that takes no
        /// image holds none.
        pub(crate) fn import_fit(&self, image_blocks: u64) -> tenta_pool_runtime::ImportFit {
            let blocks = usize::try_from(image_blocks).unwrap_or(usize::MAX);
            match self {
                Self::Dense(engine) => engine
                    .seats()
                    .import_fit(blocks, engine.import_fixed_bytes()),
                Self::Hybrid(engine) => engine
                    .seat_pool()
                    .import_fit(blocks, engine.import_fixed_bytes()),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Vision(_)
                | Self::PostNorm(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_) => tenta_pool_runtime::ImportFit {
                    image_blocks: blocks,
                    card_blocks: 0,
                    store_blocks: 0,
                    keep_blocks: 0,
                    budget: None,
                    fixed: 0,
                    block_bytes: 1,
                },
            }
        }

        /// Promises `seat` room for `positions`, or answers the shortfall.
        pub(crate) fn reserve_seat(
            &mut self,
            device: &PlatformDevice,
            seat: usize,
            positions: usize,
        ) -> crate::refusal::AppleResult<Option<(usize, usize)>> {
            match self {
                Self::Dense(engine) => engine.reserve(device.metal(), seat, positions),
                Self::Hybrid(engine) => engine.reserve(device.metal(), seat, positions),
                Self::Encoder(engine) => engine.seat_pool_mut().reserve(seat, positions),
                Self::PostNorm(engine) => engine.seat_pool_mut().reserve(seat, positions),
                Self::Speech(engine) => engine.pool_mut().reserve(seat, positions),
                Self::Vision(engine) => engine.reserve(seat, positions),
                Self::Nano(engine) => engine.reserve(device.metal(), seat, positions),
                Self::Voice(_) | Self::Patches(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "a voice has no seat",
                )),
            }
        }

        /// Gives back what `seat` holds above `positions`, answering the blocks returned. A
        /// recurrent seat is cut to zero or to what it holds, and to nothing between.
        pub(crate) fn truncate_seat(
            &mut self,
            device: &PlatformDevice,
            seat: usize,
            positions: usize,
        ) -> crate::refusal::AppleResult<usize> {
            // A seat with a verify pass to commit takes no other word but its commit and its
            // release (ABI 20: BUSY).
            if self.verify_pending(seat) {
                return Err(crate::refusal::AppleRefusal::StillHeld(
                    crate::refusal::AppleHandleKind::Model,
                ));
            }
            match self {
                Self::Dense(engine) => engine.truncate(device.metal(), seat, positions),
                Self::Hybrid(engine) => engine.truncate(device.metal(), seat, positions),
                Self::Encoder(engine) => engine.seat_pool_mut().truncate(seat, positions),
                Self::PostNorm(engine) => engine.seat_pool_mut().truncate(seat, positions),
                Self::Speech(engine) => {
                    let returned = engine.pool_mut().truncate(seat, positions)?;
                    engine.truncate(seat, positions);
                    Ok(returned)
                }
                Self::Vision(engine) => engine.pool_mut().truncate(seat, positions),
                Self::Nano(engine) => engine.truncate(seat, positions),
                Self::Patches(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "a speech-patches seat is reused whole, never cut",
                )),
                Self::Voice(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "a voice has no seat",
                )),
            }
        }

        /// Gives `seat` back whole: its blocks, its promise and, on the hybrid engine, its state.
        pub(crate) fn release_seat(
            &mut self,
            device: &PlatformDevice,
            seat: usize,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => {
                    engine.drop_cut_of(seat);
                    engine.clear_pending(seat);
                    engine.dflash_reset(seat);
                    engine.reset_draft_gate(seat);
                    engine.seats_mut().release(seat)
                }
                Self::Hybrid(engine) => engine.release(device.metal(), seat),
                Self::Encoder(engine) => engine.seat_pool_mut().release(seat),
                Self::PostNorm(engine) => engine.seat_pool_mut().release(seat),
                Self::Speech(engine) => engine.release(seat),
                Self::Vision(engine) => {
                    engine.drop_cross(seat)?;
                    engine.pool_mut().release(seat)
                }
                Self::Patches(engine) => engine.release(seat),
                Self::Nano(engine) => engine.release(seat),
                Self::Voice(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "a voice has no seat",
                )),
            }
        }

        /// **`acquire_seat`**: the lowest seat id nobody took and what it needs (a hybrid's
        /// recurrent buffers), or the code of the pool that could not give, with nothing taken.
        pub(crate) fn acquire_seat(
            &mut self,
            device: &PlatformDevice,
        ) -> crate::refusal::AppleResult<Result<usize, u32>> {
            let ids = |pool: &mut crate::seats::SeatPool| {
                Ok(match pool.first_free() {
                    Some(seat) => {
                        pool.mark_live(seat);
                        Ok(seat)
                    }
                    None => Err(tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_SEAT_IDS),
                })
            };
            match self {
                Self::Dense(engine) => ids(engine.seats_mut()),
                Self::Hybrid(engine) => engine.acquire(device.metal()),
                Self::Encoder(engine) => ids(engine.seat_pool_mut()),
                Self::PostNorm(engine) => ids(engine.seat_pool_mut()),
                Self::Speech(engine) => Ok(engine.acquire(device.metal())),
                Self::Vision(engine) => Ok(engine.acquire(device.metal())),
                Self::Patches(engine) => engine.acquire(device.metal()),
                Self::Nano(engine) => engine.acquire(device.metal()),
                Self::Voice(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "a voice has no seat",
                )),
            }
        }

        /// **`retire_seat`**: the seat's id and what it holds go back; `INVALID` for one nobody
        /// took, `BUSY` with no effect while it holds blocks or has a verify to commit.
        pub(crate) fn retire_seat(
            &mut self,
            device: &PlatformDevice,
            seat: usize,
        ) -> crate::refusal::AppleResult<()> {
            if self.verify_pending(seat) {
                return Err(crate::refusal::AppleRefusal::StillHeld(
                    crate::refusal::AppleHandleKind::Model,
                ));
            }
            match self {
                Self::Dense(engine) => {
                    engine.drop_cut_of(seat);
                    engine.seats_mut().retire(seat)?;
                    engine.clear_pending(seat);
                    engine.dflash_reset(seat);
                    engine.reset_draft_gate(seat);
                    Ok(())
                }
                Self::Hybrid(engine) => engine.retire(device.metal(), seat),
                Self::Encoder(engine) => engine.seat_pool_mut().retire(seat),
                Self::PostNorm(engine) => engine.seat_pool_mut().retire(seat),
                Self::Speech(engine) => {
                    engine.pool_mut().retire(seat)?;
                    engine.drop_cross(seat);
                    engine.release_seat_buffers(seat)
                }
                Self::Vision(engine) => {
                    engine.pool_mut().retire(seat)?;
                    engine.drop_cross(seat)?;
                    engine.release_record(seat)
                }
                Self::Patches(engine) => engine.retire(seat),
                Self::Nano(engine) => engine.retire(seat),
                Self::Voice(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "a voice has no seat",
                )),
            }
        }

        /// The seat ids nobody took and the bytes `acquire_seat` takes for one more (a hybrid's
        /// recurrent buffers, read from the buffers; every other seat is an id and a table row).
        pub(crate) fn seat_supply(&self) -> (u64, u64) {
            match self {
                Self::Dense(engine) => (engine.seats().free_ids() as u64, 0),
                Self::Hybrid(engine) => (
                    engine.seat_pool().free_ids() as u64,
                    engine.seat_state_bytes(),
                ),
                Self::Encoder(engine) => (engine.seat_pool().free_ids() as u64, 0),
                Self::PostNorm(engine) => (engine.seat_pool().free_ids() as u64, 0),
                // under the pool's budget a seat costs its record, charged at the window that makes its
                // buffers or region (never at `acquire_seat`, the coordinator's decision of 2026-12-06)
                Self::Speech(engine) => (
                    engine.pool().free_ids() as u64,
                    if engine.pool().budget().is_some() {
                        engine.seat_record_bytes()
                    } else {
                        0
                    },
                ),
                Self::Vision(engine) => (
                    engine.pool().free_ids() as u64,
                    if engine.pool().budget().is_some() {
                        engine.seat_record_bytes()
                    } else {
                        0
                    },
                ),
                Self::Nano(engine) => (engine.pool().free_ids() as u64, engine.state_bytes()),
                Self::Patches(engine) => (
                    engine.free_ids() as u64,
                    if engine.budgeted() {
                        engine.seat_record_bytes()
                    } else {
                        0
                    },
                ),
                Self::Voice(_) => (0, 0),
            }
        }

        /// **The bytes of the record an exhausted `acquire_seat` could not have**: a hybrid seat's state as it is
        /// charged (page-rounded, so a give of this many bytes backs it), any other engine's seat record.
        pub(crate) fn acquire_record_bytes(&self) -> u64 {
            match self {
                Self::Hybrid(engine) => engine.seat_state_charge(),
                _ => self.seat_supply().1,
            }
        }

        /// **Why this model cannot take a chained round reaching `reaches` now** (ABI 44 group 41), or `None`: the dense
        /// engine's rule ([`crate::engine::DenseEngine::chain_refusal`]); every other engine takes none.
        pub(crate) fn chain_refusal(&self, reaches: &[(usize, usize)]) -> Option<&'static str> {
            match self {
                Self::Dense(engine) => engine.chain_refusal(reaches),
                Self::Hybrid(engine) => engine.chain_refusal(reaches),
                _ => Some("this model takes no chained step"),
            }
        }

        /// **Enqueues a chained round** (`enqueue_step_greedy`) on the dense engine, its pass left on the device.
        pub(crate) fn enqueue_chained(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            steps: &[(usize, usize, u32, Option<usize>)],
            lane: usize,
        ) -> crate::refusal::AppleResult<ChainPass> {
            let view = view_of(arena)?;
            match self {
                Self::Dense(engine) => engine.enqueue_chained(device.metal(), &view, steps, lane),
                Self::Hybrid(engine) => engine.enqueue_chained(device.metal(), &view, steps, lane),
                _ => Err(crate::refusal::AppleRefusal::ChainWaits(
                    "this model takes no chained step",
                )),
            }
        }

        /// **Completes a chained round**: its pick records and its device time.
        pub(crate) fn complete_chained(
            &mut self,
            pass: ChainPass,
        ) -> crate::refusal::AppleResult<(Vec<[u32; 4]>, std::time::Duration)> {
            match self {
                Self::Dense(engine) => engine.complete_chained(pass),
                Self::Hybrid(engine) => engine.complete_chained(pass),
                _ => Err(crate::refusal::AppleRefusal::NotComputed(
                    "a chained round of a model that takes none".to_owned(),
                )),
            }
        }

        /// Every chained round of this model has completed.
        pub(crate) fn chains_completed(&mut self) {
            match self {
                Self::Dense(engine) => engine.chains_completed(),
                Self::Hybrid(engine) => engine.chains_completed(),
                _ => {}
            }
        }

        /// **Writes the side rows staged behind the chained round in lane `lane`** (ABI 79): the Stream program's.
        pub(crate) fn stage_side_rows_behind(
            &mut self,
            lane: usize,
            keys: &[Option<tenta_device::plugin::repr::SideRowKey>],
            rows: &tenta_device::plugin::repr::StepSideRows,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Hybrid(engine) => engine.stage_side_rows_behind(lane, keys, rows),
                _ => Err(crate::refusal::AppleRefusal::NotComputed(
                    "side rows staged behind a round of a model whose steps read none".to_owned(),
                )),
            }
        }

        /// Whether `seat` has a verify pass nobody has committed (ABI 20 group 22).
        pub(crate) fn verify_pending(&self, seat: usize) -> bool {
            match self {
                Self::Dense(engine) => engine.verify_pending(seat),
                Self::Hybrid(engine) => engine.verify_pending(seat),
                Self::Nano(engine) => engine.verify_pending(seat),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => false,
            }
        }

        /// The rows of the verify pass `seat` has not committed, if it has one.
        pub(crate) fn pending_rows(&self, seat: usize) -> Option<usize> {
            match self {
                Self::Dense(engine) => engine.pending_rows(seat),
                Self::Hybrid(engine) => engine.pending_rows(seat),
                Self::Nano(engine) => engine.pending_rows(seat),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => None,
            }
        }

        /// **A decode step for each of several seats in one pass**: `(seat, position, token)` per
        /// step, every seat's logits row after row. Both engines read the weights once for all
        /// of them (the dense one a streamed layer too, staged once for the pass).
        pub(crate) fn step_batch(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            steps: &[(usize, usize, u32)],
            chunk: usize,
            picked: &[super::Pick],
        ) -> crate::refusal::AppleResult<super::PassAnswers> {
            let view = view_of(arena)?;
            match self {
                Self::Dense(engine) => {
                    engine.step_batch(device.metal(), &view, steps, chunk, picked)
                }
                Self::Hybrid(engine) => engine.step_batch(device.metal(), &view, steps, picked),
                Self::Speech(engine) => {
                    let vocabulary = engine.vocabulary();
                    engine
                        .step_batch(device.metal(), view.resident, steps)
                        .map(|rows| {
                            super::PassAnswers::picked_on_the_host(&rows, vocabulary, picked)
                        })
                }
                Self::Nano(engine) => {
                    engine.step_batch(device.metal(), view.resident, steps, picked)
                }
                Self::Encoder(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "the Metal encoder does not compute generation",
                )),
                Self::Voice(_) | Self::Patches(_) | Self::Vision(_) | Self::PostNorm(_) => Err(
                    crate::refusal::AppleRefusal::NoEngine("a voice has no seat"),
                ),
            }
        }

        /// **A verify pass over several seats**: `(seat, position, tokens)` per run, every row's
        /// logits in run then token order, a row `picked` flags answered by its device pick.
        pub(crate) fn verify_batch(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            runs: &[(usize, usize, &[u32])],
            picked: &[super::Pick],
        ) -> crate::refusal::AppleResult<super::PassAnswers> {
            let view = view_of(arena)?;
            match self {
                Self::Dense(engine) => engine.verify_batch(device.metal(), &view, runs, picked),
                Self::Hybrid(engine) => engine.verify_batch(device.metal(), &view, runs, picked),
                Self::Nano(engine) => {
                    engine.verify_batch(device.metal(), view.resident, runs, picked)
                }
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "the Metal encoder does not compute generation",
                )),
            }
        }

        /// **Lends the model's own MTP head to this engine** from a drafter image's bytes; only the
        /// hybrid engine has one to lend it to.
        pub(crate) fn attach_drafter_image(
            &mut self,
            device: &PlatformDevice,
            image: &[u8],
            declared: &crate::model_load::DrafterShape,
        ) -> crate::refusal::AppleResult<()> {
            // (TF-P02-140) the Stream program follows a DFlash drafter alone
            if let Self::Hybrid(engine) = &*self
                && !matches!(declared, crate::model_load::DrafterShape::DFlash(..))
            {
                engine.refuse_for_stream("a drafter other than a DFlash one")?;
            }
            let attached = match &mut *self {
                Self::Hybrid(engine) => match declared {
                    crate::model_load::DrafterShape::Mtp(shape) => engine.attach_mtp_image(
                        device.metal(),
                        crate::hybrid::DflashImage::Bytes(image),
                        shape,
                    ),
                    crate::model_load::DrafterShape::DFlash(shape, projections) => engine
                        .attach_dflash_image(
                            device.metal(),
                            crate::hybrid::DflashImage::Bytes(image),
                            shape,
                            *projections,
                        ),
                    // its walk tables are built beside the target's head, which only the shared
                    // attach is handed
                    crate::model_load::DrafterShape::DSpine(_) => {
                        Err(crate::refusal::AppleRefusal::NotComputed(
                            "a DSpine drafter attaches from its sealed arena beside the target's"
                                .to_owned(),
                        ))
                    }
                    crate::model_load::DrafterShape::NanoMtp(_)
                    | crate::model_load::DrafterShape::NanoMixer(_) => {
                        Err(crate::refusal::AppleRefusal::NoEngine(
                            "NemoChonk Nano's head drafts for NemoChonk Nano alone",
                        ))
                    }
                },
                Self::Dense(engine) => match declared {
                    crate::model_load::DrafterShape::DFlash(shape, projections) => engine
                        .attach_dflash_image(
                            device.metal(),
                            crate::hybrid::DflashImage::Bytes(image),
                            shape,
                            *projections,
                        ),
                    _ => Err(crate::refusal::AppleRefusal::NoEngine(
                        "a dense Metal engine has no MTP head or DSpine bridge; it lends only a DFlash drafter",
                    )),
                },
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this Metal engine has no MTP head to lend a drafter to",
                )),
            };
            attached?;
            // a drafter whose partials cannot be kept is taken away again: a refused attach has no effect
            if let Err(refusal) = self.keep_verify_partials(device) {
                let _ = self.detach_drafter(device);
                return Err(refusal);
            }
            Ok(())
        }

        /// **Keeps a verify's partials at the pool's window**, a drafter attached (`keep_verify_partials` of the dense
        /// and hybrid engines; the coordinator's ruling of 2026-12-04).
        fn keep_verify_partials(
            &mut self,
            device: &PlatformDevice,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => engine.keep_verify_partials(device.metal()),
                Self::Hybrid(engine) => engine.keep_verify_partials(device.metal()),
                _ => Ok(()),
            }
        }

        /// Tests: what the engine's kept partials grew by for a verify ([`crate::engine::DenseEngine`]'s and
        /// [`crate::hybrid::HybridEngine`]'s), zero for any other engine.
        #[cfg(test)]
        pub(crate) fn verify_partials_growth(&self) -> u64 {
            match self {
                Self::Dense(engine) => engine.verify_partials_growth(),
                Self::Hybrid(engine) => engine.verify_partials_growth(),
                _ => 0,
            }
        }

        /// The head's shape this engine's model would carry, when it is a hybrid one.
        #[cfg(test)]
        pub(crate) fn mtp_shape(&self) -> Option<tenta_execution_artifact::MtpShape> {
            match self {
                Self::Hybrid(engine) => Some(engine.mtp_shape()),
                _ => None,
            }
        }

        /// [`Self::attach_drafter_image`] for a drafter whose image lies in a sealed model's arena:
        /// a DFlash or a DSpine drafter reads its card part there in place (the card holds it once,
        /// the arena kept alive by the reference), a DSpine drafter building its walk tables beside
        /// the target's head in `target` (this engine's own sealed arena); an MTP head is built from
        /// the bytes as before.
        pub(crate) fn attach_drafter_shared(
            &mut self,
            device: &PlatformDevice,
            target: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            arena: &std::sync::Arc<tenta_pool_runtime::weights::StreamArena<PlatformBuffer>>,
            image: (usize, usize),
            declared: &crate::model_load::DrafterShape,
        ) -> crate::refusal::AppleResult<()> {
            // (TF-P02-140) the Stream program follows a DFlash drafter alone
            if let Self::Hybrid(engine) = &*self
                && !matches!(declared, crate::model_load::DrafterShape::DFlash(..))
            {
                engine.refuse_for_stream("a drafter other than a DFlash one")?;
            }
            let attached = match (&mut *self, declared) {
                (Self::Hybrid(engine), crate::model_load::DrafterShape::DSpine(shape)) => {
                    let view = view_of(target)?;
                    engine.attach_dspine_image(
                        device.metal(),
                        &view,
                        crate::hybrid::DflashImage::Shared(arena, image),
                        shape,
                    )
                }
                (
                    Self::Hybrid(engine),
                    crate::model_load::DrafterShape::DFlash(shape, projections),
                ) => engine.attach_dflash_image(
                    device.metal(),
                    crate::hybrid::DflashImage::Shared(arena, image),
                    shape,
                    *projections,
                ),
                (
                    Self::Dense(engine),
                    crate::model_load::DrafterShape::DFlash(shape, projections),
                ) => engine.attach_dflash_image(
                    device.metal(),
                    crate::hybrid::DflashImage::Shared(arena, image),
                    shape,
                    *projections,
                ),
                // the head's matrices are read in place from the drafter's arena, not copied a second time
                (Self::Hybrid(engine), crate::model_load::DrafterShape::Mtp(shape)) => engine
                    .attach_mtp_image(
                        device.metal(),
                        crate::hybrid::DflashImage::Shared(arena, image),
                        shape,
                    ),
                (Self::Nano(engine), crate::model_load::DrafterShape::NanoMixer(shape)) => {
                    let view = view_of(target)?;
                    engine.attach_mixer(
                        (device.metal(), view.resident),
                        (arena, image),
                        shape.affine(),
                    )
                }
                (Self::Nano(engine), crate::model_load::DrafterShape::NanoMtp(head)) => {
                    let view = view_of(target)?;
                    engine.attach_head((device.metal(), view.resident), head, (arena, image.0))
                }
                _ => {
                    let bytes = arena
                        .bytes(image.0 as u64, image.1 as u64)
                        .ok_or(crate::refusal::AppleRefusal::OutOfRange)?;
                    self.attach_drafter_image(device, bytes, declared)
                }
            };
            attached?;
            // a drafter whose partials cannot be kept is taken away again: a refused attach has no effect
            if let Err(refusal) = self.keep_verify_partials(device) {
                let _ = self.detach_drafter(device);
                return Err(refusal);
            }
            Ok(())
        }

        /// Tests: NemoChonk Nano's head over rows a test gives it ([`crate::nano::NanoEngine::heads_behind`]).
        #[cfg(test)]
        pub(crate) fn heads_behind(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            seats: usize,
            rows: &[(u32, Vec<f32>)],
            most: usize,
        ) -> crate::refusal::AppleResult<Vec<(Vec<u32>, Vec<f32>)>> {
            let view = view_of(arena)?;
            match self {
                Self::Nano(engine) => {
                    engine.heads_behind(device.metal(), view.resident, seats, rows, most)
                }
                _ => Err(crate::refusal::AppleRefusal::NoEngine("no Nano engine")),
            }
        }

        /// The attached DSpine drafter's walk tables, for a test.
        #[cfg(test)]
        pub(crate) fn dspine_walk_tables(
            &self,
        ) -> Option<&tenta_execution_artifact::dspine_walk::WalkTables> {
            match self {
                Self::Hybrid(engine) => engine.dspine_walk_tables(),
                _ => None,
            }
        }

        /// One product of the attached DSpine drafter's matrix rows over `inputs`, for a test.
        #[cfg(test)]
        pub(crate) fn dspine_product(
            &mut self,
            device: &PlatformDevice,
            rows: (tenta_execution_artifact::DSpineMatrix, usize, usize, usize),
            inputs: &[f32],
        ) -> crate::refusal::AppleResult<Vec<f32>> {
            match self {
                Self::Hybrid(engine) => engine.dspine_product(device.metal(), rows, inputs),
                _ => Err(crate::refusal::AppleRefusal::NoEngine("no hybrid engine")),
            }
        }

        /// **`body` over the hybrid engine itself**, the device and a view of this engine's sealed
        /// arena, for a test that drives the DSpine drafter's append and draft pass.
        #[cfg(test)]
        pub(crate) fn with_hybrid<R>(
            &mut self,
            device: &PlatformDevice,
            target: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            body: impl FnOnce(
                &mut crate::hybrid::HybridEngine,
                &crate::device::MetalDevice,
                &crate::engine::ArenaView<'_>,
            ) -> crate::refusal::AppleResult<R>,
        ) -> crate::refusal::AppleResult<R> {
            let view = view_of(target)?;
            match self {
                Self::Hybrid(engine) => body(engine, device.metal(), &view),
                _ => Err(crate::refusal::AppleRefusal::NoEngine("no hybrid engine")),
            }
        }

        /// **Cuts the dense or the hybrid engine's kept pass scratch for passes of at most `chunk` rows** at what the working
        /// set prices it (the memory contract's C1.3 and C6); every other engine cuts its buffers with itself.
        pub(crate) fn cut_pass_scratch(
            &mut self,
            device: &PlatformDevice,
            shape: &tenta_device::plugin::repr::ModelShapeRepr,
            chunk: u64,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => engine.cut_pass_scratch(device.metal(), shape, chunk),
                Self::Hybrid(engine) => engine.cut_pass_scratch(device.metal(), chunk),
                _ => Ok(()),
            }
        }

        /// **The tokens no pick of the model's rows answers** (ABI 85, the load snapshot's): the dense and hybrid
        /// engines (the Stream program's among them) mask them out of every row their head answers; the speech and
        /// encoder engines answer no row of a decoder's vocabulary.
        pub(crate) fn set_suppressed(
            &mut self,
            device: &PlatformDevice,
            suppressed: &[u32],
        ) -> crate::refusal::AppleResult<()> {
            let list = crate::engine::picks::SuppressedList::of(device.metal(), suppressed)?;
            match self {
                Self::Dense(engine) => engine.suppressed = list,
                Self::Hybrid(engine) => engine.suppressed = list,
                Self::Nano(engine) => engine.set_suppressed(suppressed, list),
                _ => {}
            }
            Ok(())
        }

        /// **Cuts a ring pool's rings for the policy's prompt word of `word` rows** (ADR-0069 amendment of 2026-12-05,
        /// decision 4: `W`); nothing on every other pool.
        pub(crate) fn set_ring_word(&mut self, word: usize) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => engine.set_ring_word(word),
                _ => Ok(()),
            }
        }

        /// **Binds the arena's buffers once at the load** so the first prompt does not pay their mapping
        /// ([`crate::hybrid::HybridEngine::touch_arena`]): the hybrid engine's (the Stream program's among them).
        pub(crate) fn touch_arena(
            &self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Hybrid(engine) => engine.touch_arena(device.metal(), &view_of(arena)?),
                _ => Ok(()),
            }
        }

        /// **Whether the model's seats are laid out by ring lanes** (Gemma 4, ADR-0069 amendment of 2026-12-05): a handle
        /// attaches only at its own end and a seat's image is read lane by lane.
        pub(crate) fn rings_laid_out(&self) -> bool {
            match self {
                Self::Dense(engine) => engine.seats().laned(),
                _ => false,
            }
        }

        /// **An image of `positions`'s lanes and blocks** on a pool of ring lanes (ADR-0013 amendment of 2026-12-05);
        /// `None` on every other pool, whose image is its whole blocks with no lane.
        pub(crate) fn ring_image(
            &self,
            positions: usize,
        ) -> Option<(Vec<tenta_pool_runtime::transfer::LaneLayout>, usize)> {
            match self {
                Self::Dense(engine) if engine.seats().laned() => Some((
                    engine.image_lanes(positions).ok()?,
                    engine.image_block_count(positions),
                )),
                _ => None,
            }
        }

        /// Tests: poison every kept pass working buffer before each pass takes it, on the dense or the hybrid engine.
        #[cfg(test)]
        pub(crate) fn poison_pass_scratch(
            &mut self,
            poison: bool,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => engine.poison_pass_scratch(poison),
                Self::Hybrid(engine) => engine.poison_pass_scratch(poison),
                _ => return Err(crate::refusal::AppleRefusal::NoEngine("no text engine")),
            }
            Ok(())
        }

        /// Tests: the bytes the dense or the hybrid engine's kept pass working buffers hold.
        #[cfg(test)]
        pub(crate) fn pass_scratch_bytes(&self) -> crate::refusal::AppleResult<usize> {
            match self {
                Self::Dense(engine) => Ok(engine.pass_scratch_bytes()),
                Self::Hybrid(engine) => Ok(engine.pass_scratch_bytes()),
                _ => Err(crate::refusal::AppleRefusal::NoEngine("no text engine")),
            }
        }

        /// The vocabulary the engine's head covers, for a test that builds a drafter image.
        #[cfg(test)]
        pub(crate) fn dflash_vocabulary(&self) -> usize {
            self.vocabulary()
        }

        /// Tests: the width of the residual a drafter's taps read (zero with no text engine).
        #[cfg(test)]
        pub(crate) fn dflash_hidden(&self) -> usize {
            use crate::hybrid::DrafterHost as _;
            match self {
                Self::Dense(engine) => engine.drafter_widths().hidden,
                Self::Hybrid(engine) => engine.drafter_widths().hidden,
                _ => 0,
            }
        }

        /// **Marks the passes that follow as a prompt chunk's** (a group 31/33 chunk not marked a decode row) or not: the
        /// dense and the hybrid engine's W8A8 product reads it (`prompt_rows`), and NemoChonk Nano's prompt pass; no other
        /// engine has a prompt product that a short pass would leave.
        pub(crate) fn set_prompt_rows(&mut self, prompt: bool) {
            match self {
                Self::Dense(engine) => engine.set_prompt_rows(prompt),
                Self::Hybrid(engine) => engine.set_prompt_rows(prompt),
                Self::Nano(engine) => engine.set_prompt_rows(prompt),
                _ => {}
            }
        }

        /// **Whether the engine's prompt and decode rows take different orders** (the dense engine's Gemma 4 affine
        /// planes, ADR-0050 amendment of 2026-12-15); every other engine `false`.
        pub(crate) fn orders_rows_by_kind(&self) -> bool {
            match self {
                Self::Dense(engine) => engine.orders_rows_by_kind(),
                _ => false,
            }
        }

        /// **Whether a chunk marked a decode row runs inside a packed prompt pass**
        /// ([`crate::engine::DenseEngine::decode_rows_ride`]); every other engine runs it as a pass of its own.
        pub(crate) fn decode_rows_ride(&self) -> bool {
            match self {
                Self::Dense(engine) => engine.decode_rows_ride(),
                _ => false,
            }
        }

        /// **The cut budget of the prompt word about to run** (ABI 80), `None` after it: the hybrid engine's Stream program,
        /// the dense engine's Gemma 4 program and NemoChonk Nano on the matrix units may stop a prompt pass at a layer's end;
        /// every other engine runs its passes whole.
        pub(crate) fn set_prompt_cut(&mut self, budget: Option<std::time::Duration>) {
            match self {
                Self::Hybrid(engine) => engine.set_prompt_cut(budget),
                Self::Dense(engine) => engine.set_prompt_cut(budget),
                Self::Nano(engine) => engine.set_prompt_cut(budget),
                _ => {}
            }
        }

        /// The rows that follow are a run [`Self::takes_joined`] took, or any others.
        pub(crate) fn set_prompt_run(&mut self, run: bool) {
            if let Self::Nano(engine) = self {
                engine.set_prompt_run(run);
            }
        }

        /// **Whether this engine keeps a run of one prompt's chunks that may stop** (ABI 93): NemoChonk Nano's on the matrix units,
        /// which refuses it where the pool lends it no room. Every other engine runs its chunks whole.
        pub(crate) fn takes_joined(
            &self,
            seat: usize,
            positions: &std::ops::Range<usize>,
            end: usize,
        ) -> crate::refusal::AppleResult<bool> {
            match self {
                Self::Nano(engine) => engine.takes_joined(seat, positions, end).map(|()| true),
                _ => Ok(false),
            }
        }

        /// **Sets the wide word a seat is offered** (`prompt-pass` `parameters[2]`): the hybrid engine's Stream program,
        /// before its scratch is cut, and NemoChonk Nano on the matrix units run one; offered to any other engine it is
        /// refused by name.
        pub(crate) fn set_wide_pass(
            &mut self,
            rows: Option<u64>,
        ) -> crate::refusal::AppleResult<()> {
            match (self, rows) {
                (Self::Hybrid(engine), rows) => engine.set_wide_pass(rows),
                (Self::Nano(engine), rows) => engine.set_prompt_word(rows),
                (_, None) => Ok(()),
                (_, Some(rows)) => Err(crate::refusal::AppleRefusal::PrecisionRefused(format!(
                    "a seat's widest prompt word of {rows} rows: only the Metal Stream program and NemoChonk Nano run one"
                ))),
            }
        }

        /// **The rows a promised seat's prompt is cut at** (ABI 77, `SeatReservationRepr::prompt_word`), zero where the
        /// plan's own pass cuts it: NemoChonk Nano's offered word.
        pub(crate) const fn seat_prompt_word(&self) -> usize {
            match self {
                Self::Nano(engine) => engine.prompt_word(),
                _ => 0,
            }
        }

        /// **The wide word a lone prompt's joined chunk run runs in passes of**
        /// ([`crate::hybrid::HybridEngine::wide_pass_rows`]); `None` on every other engine.
        pub(crate) fn wide_pass_rows(&self) -> Option<usize> {
            match self {
                Self::Hybrid(engine) => engine.wide_pass_rows(),
                _ => None,
            }
        }

        /// **What a packed prompt pass of several seats carries**
        /// ([`crate::hybrid::HybridEngine::prompt_packing`], [`crate::nano::NanoEngine::prompt_packing`],
        /// [`crate::engine::DenseEngine::prompt_packing`]); `None` where none runs.
        pub(crate) fn prompt_packing(&self) -> Option<crate::stream_program::PromptPacking> {
            match self {
                Self::Dense(engine) => engine.prompt_packing(),
                Self::Hybrid(engine) => engine.prompt_packing(),
                Self::Nano(engine) => engine.prompt_packing(),
                _ => None,
            }
        }

        /// **A lone prompt's joined chunk run in the Stream program's wide passes**
        /// ([`crate::hybrid::HybridEngine::step_wide`]).
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn step_wide(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            seat: usize,
            first: usize,
            tokens: &[u32],
            chunk: usize,
            pick: super::Pick,
        ) -> crate::refusal::AppleResult<super::PassAnswers> {
            let view = view_of(arena)?;
            match self {
                Self::Hybrid(engine) => {
                    engine.step_wide(device.metal(), &view, seat, first, tokens, chunk, pick)
                }
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "only the Metal Stream program runs a wide prompt pass",
                )),
            }
        }

        /// **Several seats' prompt chunks in one pass** ([`crate::hybrid::HybridEngine::step_prompts`],
        /// [`crate::nano::NanoEngine::step_prompts`]), the last row of each deciding run answered in run order. A hybrid
        /// model's packed pass takes no image row: its executor packs no chunk of a seat that took one.
        pub(crate) fn step_prompts(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            runs: &[super::PackedPrompt<'_>],
        ) -> crate::refusal::AppleResult<super::PassAnswers> {
            let view = view_of(arena)?;
            let pictured = |run: &super::PackedPrompt<'_>| {
                run.images.is_some_and(|own| !own.plan.segments.is_empty())
            };
            match self {
                Self::Hybrid(_) | Self::Dense(_) if runs.iter().any(pictured) => {
                    Err(crate::refusal::AppleRefusal::NotComputed(
                        "image rows in this engine's packed prompt pass".to_owned(),
                    ))
                }
                Self::Dense(engine) => engine.step_prompts(device.metal(), &view, runs),
                Self::Hybrid(engine) => {
                    let runs = runs
                        .iter()
                        .map(|run| (run.seat, run.first, run.tokens, run.pick));
                    engine.step_prompts(device.metal(), &view, &runs.collect::<Vec<_>>())
                }
                Self::Nano(engine) => engine.step_prompts(device.metal(), view.resident, runs),
                _ => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this Metal engine packs no prompt chunks",
                )),
            }
        }

        /// **The host's gate let `seat`'s request go** (ABI 86's `let_go_drafting`): the attached drafter feeds it nothing
        /// more and drafts it nothing; a DFlash drafter lets its context go at the next pass that carries it, and the
        /// hybrid's DSpine and MTP heads drop their parked proposals at the word and their state at that pass. The mark
        /// stands until the seat's next request starts. NemoChonk Nano's head gives the seat's record back at the word.
        /// Any other engine holds no drafter.
        ///
        /// # Errors
        /// A record the pool does not take back.
        pub(crate) fn let_go_drafting(&mut self, seat: usize) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => engine.let_go_drafting(seat),
                Self::Hybrid(engine) => engine.let_go_drafting(seat),
                Self::Nano(engine) => return engine.let_go_drafting(seat),
                _ => {}
            }
            Ok(())
        }

        /// **Whether the host's gate let `seat` go and its next request has not started** (ABI 86), for any drafter.
        pub(crate) fn drafting_let_go(&self, seat: usize) -> bool {
            match self {
                Self::Dense(engine) => engine.drafter_let_go(seat),
                Self::Hybrid(engine) => engine.drafting_let_go_of(seat),
                Self::Nano(engine) => engine.drafting_let_go(seat),
                _ => false,
            }
        }

        /// **Where the prompt the seat's next prefill call belongs to ends** (ABI 48, `prompt_end`): a drafter skips
        /// the rows its window will not hold by then (a hybrid engine's whole passes, either engine's follows' leading
        /// rows).
        pub(crate) fn note_prompt_end(&mut self, seat: usize, prompt_end: Option<usize>) {
            match self {
                Self::Dense(engine) => engine.note_prompt_end(seat, prompt_end),
                Self::Hybrid(engine) => engine.note_prompt_end(seat, prompt_end),
                Self::Nano(engine) => engine.note_prompt_end(seat, prompt_end),
                _ => {}
            }
        }

        /// Tests: the prompt passes the attached drafter passed over (ABI 48).
        #[cfg(test)]
        pub(crate) fn drafter_passed_over(&self) -> u64 {
            match self {
                Self::Hybrid(engine) => engine.drafter_passed_over(),
                _ => 0,
            }
        }

        /// Tests: the rows the attached drafter's planned follows hold, not yet run.
        #[cfg(test)]
        pub(crate) fn drafter_planned_rows(&self) -> usize {
            match self {
                Self::Hybrid(engine) => engine.drafter_planned_rows(),
                _ => 0,
            }
        }

        /// Tests: every drafter context follow runs at once, as before the stash.
        #[cfg(test)]
        pub(crate) fn drafter_stash_off(&mut self, off: bool) {
            if let Self::Hybrid(engine) = self {
                engine.drafter_stash_off(off);
            }
        }

        /// What the attached DFlash drafter's last follow and last draft made, its stash and its stage (tests).
        #[cfg(test)]
        pub(crate) fn dflash_made(&self) -> Option<(Vec<u64>, Vec<u64>, u64, u64)> {
            use crate::hybrid::DrafterHost as _;
            match self {
                Self::Hybrid(engine) => engine.dflash_slot().as_ref(),
                Self::Dense(engine) => engine.dflash_slot().as_ref(),
                _ => None,
            }
            .map(|state| state.made_figures())
        }

        /// Attaches a DFlash image with a seat's ring cut to `ring` positions.
        #[cfg(test)]
        pub(crate) fn attach_dflash_ring(
            &mut self,
            device: &PlatformDevice,
            image: &[u8],
            shape: &tenta_execution_artifact::DFlashShape,
            ring: usize,
            kept: usize,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Hybrid(engine) => {
                    engine.detach_mtp();
                    engine.attach_dflash_ring(device.metal(), image, shape, ring, kept)
                }
                Self::Dense(engine) => {
                    use crate::hybrid::DflashDrive as _;
                    engine.attach_dflash_ring(device.metal(), image, shape, ring, kept)
                }
                _ => Err(crate::refusal::AppleRefusal::NoEngine("no text engine")),
            }
        }

        /// Attaches a DFlash image with a seat's ring cut to `ring` positions in a pool of `rings`.
        #[cfg(test)]
        pub(crate) fn attach_dflash_pool(
            &mut self,
            device: &PlatformDevice,
            image: &[u8],
            shape: &tenta_execution_artifact::DFlashShape,
            ring: (usize, usize),
            rings: usize,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Hybrid(engine) => {
                    engine.detach_mtp();
                    engine.attach_dflash_pool(device.metal(), image, shape, ring, rings)
                }
                _ => Err(crate::refusal::AppleRefusal::NoEngine("no hybrid engine")),
            }
        }

        /// Tests: puts an empty text engine's pool under `OneBudget(P)` of `bytes`.
        #[cfg(test)]
        pub(crate) fn hold_under_budget(
            &mut self,
            device: &PlatformDevice,
            bytes: u64,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Hybrid(engine) => engine.hold_under_budget(device.metal(), bytes),
                Self::Dense(engine) => engine.hold_under_budget(device.metal(), bytes),
                _ => Err(crate::refusal::AppleRefusal::NoEngine("no text engine")),
            }
        }

        /// Tests: takes a hybrid engine's pool off its budget, its device account given back.
        #[cfg(test)]
        pub(crate) fn leave_budget(&mut self) {
            if let Self::Hybrid(engine) = self {
                engine.leave_budget();
            }
        }

        /// Tests: what the hybrid engine allocated for everything its pool's budget charges.
        #[cfg(test)]
        pub(crate) fn allocated_request_bytes(&self) -> u64 {
            match self {
                Self::Hybrid(engine) => engine.allocated_request_bytes(),
                Self::Dense(engine) => engine.allocated_request_bytes(),
                Self::Speech(engine) => engine.allocated_seat_bytes(),
                Self::Vision(engine) => engine.allocated_seat_bytes(),
                _ => 0,
            }
        }

        /// Tests: gives a hybrid engine's spare states back to its budget.
        #[cfg(test)]
        pub(crate) fn release_budget_spares(&mut self) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Hybrid(engine) => engine.release_budget_spares(),
                _ => Ok(()),
            }
        }

        /// Tests: cuts a hybrid engine's caches past their live blocks, answering the seconds.
        #[cfg(test)]
        pub(crate) fn cut_budget_caches(
            &mut self,
            device: &PlatformDevice,
        ) -> crate::refusal::AppleResult<f64> {
            match self {
                Self::Hybrid(engine) => engine.cut_budget_caches(device.metal()),
                _ => Err(crate::refusal::AppleRefusal::NoEngine("no hybrid engine")),
            }
        }

        /// Tests: the bytes of the smallest of a hybrid seat's recurrent buffers.
        #[cfg(test)]
        pub(crate) fn smallest_state_buffer(&self) -> usize {
            match self {
                Self::Hybrid(engine) => engine.smallest_state_buffer(),
                _ => usize::MAX,
            }
        }

        /// **The bytes the pool has mapped now** under `OneBudget(P)` ([`crate::seats::SeatPool::budget_mapped`]):
        /// the placement report's `cache_bytes` under `POOL_ONE_BUDGET`.
        pub(crate) fn budget_mapped(&self) -> Option<u64> {
            match self {
                Self::Hybrid(engine) => engine.seat_pool().budget_mapped(),
                Self::Dense(engine) => engine.seats().budget_mapped(),
                Self::Speech(engine) => engine.pool().budget_mapped(),
                Self::Vision(engine) => engine.pool().budget_mapped(),
                Self::Patches(engine) => engine.pool().budget_mapped(),
                Self::Nano(engine) => engine.pool().budget_mapped(),
                Self::Encoder(_) | Self::PostNorm(_) | Self::Voice(_) => None,
            }
        }

        /// Tests: the hybrid engine's budget figures under `OneBudget(P)`.
        #[cfg(test)]
        pub(crate) fn budget_figures(&self) -> Option<crate::seats::BudgetFigures> {
            match self {
                Self::Hybrid(engine) => engine.budget_figures(),
                Self::Dense(engine) => engine.budget_figures(),
                Self::Speech(engine) => engine.budget_figures(),
                Self::Vision(engine) => engine.budget_figures(),
                _ => None,
            }
        }

        /// Tests: the DFlash pool's ring `seat` holds, the pool's rings and the context it holds.
        #[cfg(test)]
        pub(crate) fn dflash_ring_of(&self, seat: usize) -> (Option<usize>, usize, Option<usize>) {
            match self {
                Self::Hybrid(engine) => engine.dflash_ring_of(seat),
                _ => (None, 0, None),
            }
        }

        /// Tests: `seat` asked a draft (the host's ask, which keeps a drafting seat fed past the shared idle rule's
        /// passes), with no draft made.
        #[cfg(test)]
        pub(crate) fn note_dflash_asked(&mut self, seat: usize) {
            if let Self::Hybrid(engine) = self {
                engine.drafter_note_asked(seat);
            }
        }

        /// One draft pass over `(seat, anchor)` requests, bypassing the ahead-of-time draft.
        #[cfg(test)]
        pub(crate) fn dflash_batch(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            requests: &[(usize, u32)],
            want: usize,
        ) -> crate::refusal::AppleResult<Vec<Vec<u32>>> {
            let view = view_of(arena)?;
            match self {
                Self::Hybrid(engine) => {
                    let requests: Vec<_> = requests
                        .iter()
                        .map(|&(seat, anchor)| crate::hybrid::DflashRequest { seat, anchor })
                        .collect();
                    engine.dflash_draft(device.metal(), &view, &requests, want)
                }
                Self::Dense(engine) => {
                    use crate::hybrid::DflashDrive as _;
                    let requests: Vec<_> = requests
                        .iter()
                        .map(|&(seat, anchor)| crate::hybrid::DflashRequest { seat, anchor })
                        .collect();
                    engine.dflash_draft(device.metal(), &view, &requests, want)
                }
                _ => Err(crate::refusal::AppleRefusal::NoEngine("no text engine")),
            }
        }

        /// One DSpine draft over `(seat, anchor)` requests, bypassing the draft made ahead.
        #[cfg(test)]
        pub(crate) fn dspine_batch(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            requests: &[(usize, u32)],
            want: usize,
        ) -> crate::refusal::AppleResult<Vec<Vec<u32>>> {
            let view = view_of(arena)?;
            match self {
                Self::Hybrid(engine) => engine.dspine_draft(device.metal(), &view, requests, want),
                _ => Err(crate::refusal::AppleRefusal::NoEngine("no hybrid engine")),
            }
        }

        /// Tests: whether the MTP head holds a draft made ahead for `seat`, and the positions its cache follows.
        #[cfg(test)]
        pub(crate) fn mtp_seat_view(&self, seat: usize) -> Option<(bool, usize)> {
            match self {
                Self::Hybrid(engine) => engine.mtp_seat_view(seat),
                _ => None,
            }
        }

        /// One MTP draft pass over `(seat, token)` requests, bypassing the ahead-of-time draft.
        #[cfg(test)]
        pub(crate) fn mtp_batch(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            requests: &[(usize, u32)],
            depth: usize,
        ) -> crate::refusal::AppleResult<Vec<Vec<u32>>> {
            let view = view_of(arena)?;
            match self {
                Self::Hybrid(engine) => {
                    engine.mtp_draft_rows(device.metal(), &view, requests, depth)
                }
                _ => Err(crate::refusal::AppleRefusal::NoEngine("no hybrid engine")),
            }
        }

        /// Takes the drafter away.
        /// **Takes the drafter away** and gives back what it grew of the target's scratch (its verifies' partials and its
        /// capture), so the device holds what the host still charges.
        ///
        /// # Errors
        /// A refused allocation of the target's own narrower buffers; the drafter is detached all the same.
        pub(crate) fn detach_drafter(
            &mut self,
            device: &PlatformDevice,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Hybrid(engine) => {
                    engine.detach_mtp();
                    engine.detach_dflash();
                    engine.detach_dspine();
                    engine.drop_drafter_scratch(device.metal())
                }
                Self::Dense(engine) => {
                    engine.detach_dflash();
                    engine.drop_drafter_scratch(device.metal())
                }
                Self::Nano(engine) => engine.detach_head(),
                _ => Ok(()),
            }
        }

        /// Whether the attached head can draft for `seat` now.
        pub(crate) fn can_draft(&self, seat: usize) -> bool {
            match self {
                Self::Hybrid(engine) => {
                    engine.mtp_can_draft(seat)
                        || engine.dflash_can_draft(seat)
                        || engine.dspine_can_draft(seat)
                }
                Self::Dense(engine) => engine.dflash_can_draft(seat),
                Self::Nano(engine) => engine.can_draft(seat),
                _ => false,
            }
        }

        /// Whether `seat`'s drafter context went by the idle rule, not by a fault.
        pub(crate) fn drafter_went_idle(&self, seat: usize) -> bool {
            match self {
                Self::Hybrid(engine) => engine.dflash_went_idle(seat),
                Self::Dense(engine) => engine.dflash_went_idle(seat),
                _ => false,
            }
        }

        /// Starts the MTP head at `position` for `seat`, as an attach does.
        #[cfg(test)]
        pub(crate) fn start_head_at(&mut self, seat: usize, position: usize) {
            if let Self::Hybrid(engine) = self {
                engine.mtp_start_at(seat, position);
            }
        }

        /// The MTP head's cache of `seat` (see `HybridEngine::mtp_rows`).
        #[cfg(test)]
        pub(crate) fn head_rows(&self, seat: usize) -> Option<(usize, usize, Vec<f32>, Vec<f32>)> {
            match self {
                Self::Hybrid(engine) => engine.mtp_rows(seat),
                _ => None,
            }
        }

        /// Poisons the MTP head's cache of `seat` from physical row `row` on.
        #[cfg(test)]
        pub(crate) fn poison_head_from(&mut self, seat: usize, row: usize) {
            if let Self::Hybrid(engine) = self {
                engine.mtp_poison_from(seat, row);
            }
        }

        /// The most tokens one draft proposes: the DFlash or DSpine block less its anchor, or the
        /// MTP head's chain.
        pub(crate) fn draft_limit(&self) -> usize {
            match self {
                Self::Hybrid(engine) if engine.dspine_block() > 0 => engine.dspine_block(),
                Self::Hybrid(engine) if engine.dflash_block() > 0 => engine.dflash_block(),
                Self::Dense(engine) if engine.dflash_block() > 0 => engine.dflash_block(),
                Self::Nano(engine) => engine.draft_limit(),
                _ => super::MTP_DRAFT_DEPTH,
            }
        }

        /// **The draw `seat` drafts under from now on** (ABI 46), `params` its next draft's first proposal's, `None` greedily:
        /// a DFlash drafter that selects its paths; any other proposes its greedy tokens whatever the draw.
        pub(crate) fn draft_under(
            &mut self,
            seat: usize,
            params: Option<tenta_device::plugin::repr::SamplingParamsRepr>,
        ) {
            match self {
                Self::Hybrid(engine) => engine.dflash_draft_under(seat, params),
                Self::Dense(engine) => engine.dflash_draft_under(seat, params),
                _ => {}
            }
        }

        /// **`tokens`, `seat`'s draft after `anchor`, as the records `draft_sampled` answers**, the count written: each what it
        /// was drawn from, or the point mass on its token.
        pub(crate) fn drawn_drafts(
            &self,
            seat: usize,
            anchor: u32,
            tokens: &[u32],
            out: &mut [tenta_device::plugin::repr::DraftProposalRepr],
        ) -> usize {
            match self {
                Self::Hybrid(engine) if engine.dflash_block() > 0 => {
                    engine.dflash_drawn(seat, anchor, tokens, out)
                }
                Self::Dense(engine) => engine.dflash_drawn(seat, anchor, tokens, out),
                _ => tenta_pool_runtime::selector::DrawnDrafts::default().answer(
                    (seat, 0, anchor),
                    tokens,
                    out,
                ),
            }
        }

        /// **Up to `depth` tokens the head drafts for `seat`** after `last_token`.
        pub(crate) fn draft_tokens(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            seat: usize,
            last_token: u32,
            depth: usize,
        ) -> crate::refusal::AppleResult<Vec<u32>> {
            let view = view_of(arena)?;
            match self {
                // a seat whose verify could not back its checkpoint drafts nothing (no room asked, nothing held)
                Self::Hybrid(engine) if !engine.can_back_a_shadow(seat) => Ok(Vec::new()),
                Self::Hybrid(engine) if engine.dspine_block() > 0 => {
                    engine.dspine_draft_one(device.metal(), &view, seat, last_token, depth)
                }
                Self::Hybrid(engine) if engine.dflash_block() > 0 => {
                    engine.dflash_draft_one(device.metal(), &view, seat, last_token, depth)
                }
                Self::Hybrid(engine) => {
                    engine.mtp_draft(device.metal(), &view, seat, last_token, depth)
                }
                Self::Dense(engine) if engine.dflash_block() > 0 => {
                    // a seat the gate let go asks nothing of the draft gate either (ABI 86)
                    if !engine.drafter_let_go(seat) {
                        engine.note_draft_asked(seat);
                    }
                    engine.dflash_draft_one(device.metal(), &view, seat, last_token, depth)
                }
                Self::Nano(engine) if engine.has_head() => {
                    engine.draft(device.metal(), view.resident, seat, last_token, depth)
                }
                Self::Dense(_)
                | Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Nano(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "this Metal engine has no MTP head",
                )),
            }
        }

        /// Ends `seat`'s verify keeping its first `kept` rows.
        pub(crate) fn commit_verified(
            &mut self,
            device: &PlatformDevice,
            seat: usize,
            kept: usize,
        ) -> crate::refusal::AppleResult<()> {
            match self {
                Self::Dense(engine) => engine.commit_verified(seat, kept),
                Self::Hybrid(engine) => engine.commit_verified(device.metal(), seat, kept),
                Self::Nano(engine) => engine.commit_verified(seat, kept),
                Self::Encoder(_)
                | Self::Speech(_)
                | Self::Voice(_)
                | Self::Patches(_)
                | Self::Vision(_)
                | Self::PostNorm(_) => Err(crate::refusal::AppleRefusal::NoEngine(
                    "the Metal encoder does not compute generation",
                )),
            }
        }

        /// Positions the first seat holds (tests only).
        #[cfg(test)]
        pub(crate) fn held(&self) -> usize {
            match self {
                Self::Dense(engine) => engine.seats().held(0),
                Self::Hybrid(engine) => engine.held(),
                Self::Encoder(engine) => engine.seat_pool().held(0),
                Self::Speech(engine) => engine.pool().held(0),
                Self::Nano(engine) => engine.pool().held(0),
                Self::Voice(_) | Self::Patches(_) | Self::Vision(_) | Self::PostNorm(_) => 0,
            }
        }

        /// Whether each staging slot of a streamed dense engine holds nothing but zeros (tests only).
        #[cfg(test)]
        pub(crate) fn staging_slots_zeroed(&self) -> Vec<bool> {
            match self {
                Self::Dense(engine) => engine.staging_slots_zeroed(),
                Self::Hybrid(engine) => engine.staging_slots_zeroed(),
                _ => Vec::new(),
            }
        }

        /// One engine step on the first seat with any pass length, as the tests drive the engine's
        /// own refusals (the ABI's window check stands in front of some of them).
        #[cfg(test)]
        pub(crate) fn step_directly(
            &mut self,
            device: &PlatformDevice,
            arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            first: usize,
            tokens: &[u32],
            chunk: usize,
        ) -> crate::refusal::AppleResult<Vec<f32>> {
            self.step_from(device, arena, 0, first, tokens, chunk, super::Pick::Logits)
                .map(super::PassAnswers::into_rows)
        }
    }

    /// The schedule class ADR-0016 gives a dense transformer.
    const DENSE_SCHEDULE_CLASS: u32 = 0;

    /// The engine's view of a sealed arena: its buffers, and the spill file and plan of a run.
    fn view_of(
        arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
    ) -> crate::refusal::AppleResult<crate::engine::ArenaView<'_>> {
        let stream = arena.stream();
        Ok(crate::engine::ArenaView {
            resident: arena.resident().metal(),
            tail: match stream {
                Some(stream) => Some((
                    stream.tail.metal(),
                    usize::try_from(stream.plan.tail_start())
                        .map_err(|_| crate::refusal::AppleRefusal::OutOfRange)?,
                )),
                None => None,
            },
            stream: stream.map(|stream| (&stream.spill, &stream.plan)),
        })
    }

    /// The page the kernel maps memory in.
    pub(crate) use crate::vision::tower_working_set;

    pub(crate) fn page_bytes() -> Option<u64> {
        Some(ffi::page_bytes() as u64).filter(|page| page.is_power_of_two())
    }

    /// `vm.vm_page_free_target` pages, in bytes: the free memory the kernel keeps for itself.
    pub(crate) fn kernel_reserve_bytes() -> Option<u64> {
        let pages = ffi::sysctl_unsigned(c"vm.vm_page_free_target")?;
        pages.checked_mul(page_bytes()?)
    }

    /// What the whole system has wired, or `None` where the kernel does not answer it.
    pub(crate) fn wired_bytes() -> Option<u64> {
        ffi::wired_pages()?.checked_mul(page_bytes()?)
    }

    /// This process's physical footprint, or `None` where the kernel does not answer it.
    pub(crate) fn process_footprint_bytes() -> Option<u64> {
        ffi::task_phys_footprint().filter(|bytes| *bytes > 0)
    }

    /// What this process has allocated through the system's default Metal device now
    /// (`MTLDevice.currentAllocatedSize`, without the files mapped into it: `crate::device::device_count`), or `None`
    /// where there is no device.
    pub(crate) fn device_allocated_bytes() -> Option<u64> {
        ffi::MtlDevice::system_default()
            .map(|device| crate::device::device_count(crate::device::allocated_now(&device)))
    }

    /// The kernel's page counters [`crate::placement::reclaimable_room`] is made of, or `None`
    /// where the kernel does not publish one of them.
    pub(crate) fn os_page_counts() -> Option<crate::placement::OsPageCounts> {
        // the counters' numeric names are looked up once; each value is read live at every call
        static NAMES: std::sync::OnceLock<Option<[ffi::SysctlName; 5]>> =
            std::sync::OnceLock::new();
        let names = NAMES
            .get_or_init(|| {
                Some([
                    ffi::SysctlName::of(c"vm.page_free_count")?,
                    ffi::SysctlName::of(c"vm.page_pageable_external_count")?,
                    ffi::SysctlName::of(c"vm.page_purgeable_count")?,
                    ffi::SysctlName::of(c"vm.page_purgeable_wired_count")?,
                    ffi::SysctlName::of(c"vm.vm_page_free_target")?,
                ])
            })
            .as_ref()?;
        Some(crate::placement::OsPageCounts {
            free: names[0].unsigned()?,
            pageable_external: names[1].unsigned()?,
            purgeable: names[2].unsigned()?,
            purgeable_wired: names[3].unsigned()?,
            free_target: names[4].unsigned()?,
        })
    }

    /// `kern.osrelease`: the Darwin kernel release this process runs on.
    pub(crate) fn kernel_release() -> Option<String> {
        ffi::sysctl_string(c"kern.osrelease")
    }
}

#[cfg(not(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
)))]
mod imp {
    use crate::capability::DeviceFacts;
    use crate::error::MetalError;

    /// No Metal device exists in this build.
    pub(crate) enum PlatformDevice {}

    /// No promise exists in this build.
    pub(crate) enum PlatformPromise {}

    impl PlatformDevice {
        pub(crate) fn open_default() -> Result<Self, MetalError> {
            Err(MetalError::NoDevice)
        }

        pub(crate) fn can_give(&self) -> u64 {
            match *self {}
        }

        pub(crate) fn facts(&self) -> DeviceFacts {
            match *self {}
        }

        pub(crate) fn owned_allocated_bytes(&self) -> u64 {
            match *self {}
        }

        pub(crate) fn allocate_as(
            &self,
            _holding: super::HeldAs,
            _bytes: usize,
        ) -> Result<PlatformBuffer, MetalError> {
            match *self {}
        }

        pub(crate) fn graph_engine_compiles(&self, _operand_terms: u32) -> bool {
            match *self {}
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn graph_prepare(
            &self,
            _program: &tenta_schedule::graph::GraphProgram,
            _fused: &tenta_schedule::graph::FusedProgram,
            _elided: &[(usize, usize)],
            _groups: &[Vec<tenta_schedule::graph::GroupMember>],
            _pads: &[(usize, [u64; 4])],
            _weight_offsets: &[u64],
            _operand_terms: u32,
            _bytes: &[crate::graph_host::ByteInput],
            _kept: &mut PlatformKeptRun,
        ) -> Result<usize, MetalError> {
            match *self {}
        }

        pub(crate) fn graph_kept_at_load(
            &self,
            _promise: Option<&mut PlatformPromise>,
            _filters: &[crate::graph_host::TapFilter],
            _weights: &PlatformBuffer,
            _seats: usize,
            _bytes: [usize; 4],
        ) -> Result<PlatformKeptRun, bool> {
            match *self {}
        }

        pub(crate) fn resident_soon(&self) -> fn() {
            match *self {}
        }

        pub(crate) fn room_now(&self) -> u64 {
            match *self {}
        }

        pub(crate) fn named(
            &self,
            _refusal: crate::refusal::AppleRefusal,
        ) -> crate::refusal::AppleRefusal {
            match *self {}
        }

        pub(crate) fn promised(&self) -> u64 {
            match *self {}
        }

        pub(crate) fn backed(&self) -> u64 {
            match *self {}
        }

        pub(crate) fn report_baseline(&self, _headroom: u64, _total: u64) -> u64 {
            match *self {}
        }

        pub(crate) fn promise_fixed(&self, _bytes: u64) -> Result<PlatformPromise, u64> {
            match *self {}
        }

        pub(crate) fn promise_graph(
            &self,
            _bytes: u64,
        ) -> Result<PlatformPromise, tenta_cache::one_budget::Shortfall> {
            match *self {}
        }

        pub(crate) fn allocate_promised(
            &self,
            _promise: &mut PlatformPromise,
            _bytes: usize,
        ) -> Result<PlatformBuffer, MetalError> {
            match *self {}
        }

        pub(crate) fn make_library(&self) {
            match *self {}
        }

        pub(crate) fn submit_empty(&self) -> Result<(), MetalError> {
            match *self {}
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn run_graph(
            &self,
            _program: &tenta_schedule::graph::GraphProgram,
            _fused: &tenta_schedule::graph::FusedProgram,
            _elided: &[(usize, usize)],
            _groups: &[Vec<tenta_schedule::graph::GroupMember>],
            _pads: &[(usize, [u64; 4])],
            _symbols: &std::collections::BTreeMap<u32, (u64, u64)>,
            _weight_offsets: &[u64],
            _operand_terms: u32,
            _bytes: &[crate::graph_host::ByteInput],
            _kept: &mut PlatformKeptRun,
            _arenas: &mut [&mut PlatformBuffer],
            _weights: &mut PlatformBuffer,
            _first: usize,
            _in_flight: Option<&mut Option<PlatformInFlight>>,
            _inputs: &[&[&[u8]]],
            _outputs: &mut [&mut [&mut [u8]]],
        ) -> Result<f64, MetalError> {
            match *self {}
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn read_graph_outputs(
            &self,
            _program: &tenta_schedule::graph::GraphProgram,
            _fused: &tenta_schedule::graph::FusedProgram,
            _elided: &[(usize, usize)],
            _groups: &[Vec<tenta_schedule::graph::GroupMember>],
            _pads: &[(usize, [u64; 4])],
            _symbols: &std::collections::BTreeMap<u32, (u64, u64)>,
            _weight_offsets: &[u64],
            _operand_terms: u32,
            _bytes: &[crate::graph_host::ByteInput],
            _kept: &PlatformKeptRun,
            _first: usize,
            _input_lengths: &[usize],
            _outputs: &mut [&mut [&mut [u8]]],
            _check: bool,
        ) -> Result<(), MetalError> {
            match *self {}
        }
    }

    /// No graph call is ever in flight in this build.
    pub(crate) enum PlatformInFlight {}

    impl PlatformInFlight {
        pub(crate) fn state(&self) -> Option<bool> {
            match *self {}
        }

        pub(crate) fn finish(self) -> Result<(), MetalError> {
            match self {}
        }
    }

    /// No Metal buffer exists in this build.
    pub(crate) enum PlatformBuffer {}

    /// What a graph load keeps between its runs: nothing where no device opens.
    #[derive(Default)]
    pub(crate) struct PlatformKeptRun(());

    impl PlatformBuffer {
        pub(crate) fn len(&self) -> usize {
            match *self {}
        }

        pub(crate) fn allocated_bytes(&self) -> u64 {
            match *self {}
        }

        pub(crate) fn bytes(&self) -> &[u8] {
            match *self {}
        }

        pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
            match *self {}
        }

        pub(crate) fn load_memory(&self) -> std::sync::Arc<dyn crate::load_check::ArenaBytes> {
            match *self {}
        }
    }

    /// No engine exists in this build.
    pub(crate) enum PlatformEngine {}

    /// No chained round exists in this build.
    pub(crate) enum ChainPass {}

    impl ChainPass {
        pub(crate) fn state(&self) -> Option<bool> {
            match *self {}
        }

        pub(crate) fn waits_behind(&self) -> bool {
            match *self {}
        }

        pub(crate) fn lane(&self) -> usize {
            match *self {}
        }

        pub(crate) fn release_behind(&self) {
            match *self {}
        }

        pub(crate) fn cancel_behind(&self) {
            match *self {}
        }
    }

    impl PlatformEngine {
        pub(crate) fn set_lone_decode_row(&mut self, _on: bool) {
            match *self {}
        }

        pub(crate) fn set_prompt_exact(&mut self, _exact: bool) {
            match *self {}
        }

        pub(crate) fn stage_side_rows(
            &mut self,
            _rows: tenta_device::plugin::repr::StepSideRows,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn set_prompt_int8(&mut self, _on: bool) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn set_token_int8(
            &mut self,
            _on: bool,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn lay_token_int8(
            &mut self,
            _arena: &mut tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn prompt_product(&self) -> crate::precision::PromptProduct {
            match *self {}
        }

        pub(crate) fn verify_lanes(&self) -> Option<u64> {
            match *self {}
        }

        pub(crate) fn cut_voice(
            device: &PlatformDevice,
            _metadata: &tenta_execution_artifact::ResidentMetadata,
            _constants: &[u8],
        ) -> crate::refusal::AppleResult<Self> {
            match *device {}
        }

        pub(crate) fn cut_patches(
            device: &PlatformDevice,
            _metadata: &tenta_execution_artifact::ResidentMetadata,
            _weights_base: usize,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _seats: crate::placement::SeatPlan,
        ) -> crate::refusal::AppleResult<Self> {
            match *device {}
        }

        pub(crate) fn cut_nano(
            device: &PlatformDevice,
            _geometry: &[tenta_execution_artifact::NanoRowGeometry],
            _metadata: &tenta_execution_artifact::ResidentMetadata,
            _bases: (usize, usize),
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _seats: crate::placement::SeatPlan,
            _asked: crate::nano_price::NanoAsked,
        ) -> crate::refusal::AppleResult<Self> {
            match *device {}
        }

        pub(crate) fn cut_vision(
            device: &PlatformDevice,
            _metadata: &tenta_execution_artifact::ResidentMetadata,
            _spans: [(usize, usize); 2],
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _policy_exact: (&tenta_device::plugin::repr::WorkspacePolicyRepr, bool),
            _account: (u64, u64),
        ) -> crate::refusal::AppleResult<Self> {
            match *device {}
        }

        pub(crate) fn cut_post_norm(
            device: &PlatformDevice,
            _metadata: &tenta_execution_artifact::ResidentMetadata,
            _weights: (usize, usize),
            _constants: &[u8],
            _seats_window: (usize, usize),
            _account: (u64, u64),
        ) -> crate::refusal::AppleResult<Self> {
            match *device {}
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn cut(
            device: &PlatformDevice,
            _metadata: &tenta_execution_artifact::ResidentMetadata,
            _constants: &[u8],
            _weights_base: usize,
            _constants_base: usize,
            _seats: crate::placement::SeatPlan,
            _streaming: Option<&tenta_pool_runtime::weights::WeightPlan>,
        ) -> crate::refusal::AppleResult<Self> {
            match *device {}
        }

        pub(crate) fn cut_pass_scratch(
            &mut self,
            device: &PlatformDevice,
            _shape: &tenta_device::plugin::repr::ModelShapeRepr,
            _chunk: u64,
        ) -> crate::refusal::AppleResult<()> {
            match *device {}
        }

        pub(crate) fn set_suppressed(
            &mut self,
            _device: &PlatformDevice,
            _suppressed: &[u32],
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn set_ring_word(&mut self, _word: usize) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn touch_arena(
            &self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn rings_laid_out(&self) -> bool {
            match *self {}
        }

        pub(crate) fn ring_image(
            &self,
            _positions: usize,
        ) -> Option<(Vec<tenta_pool_runtime::transfer::LaneLayout>, usize)> {
            match *self {}
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn step_from(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _seat: usize,
            _first: usize,
            _tokens: &[u32],
            _chunk: usize,
            _pick: super::Pick,
        ) -> crate::refusal::AppleResult<super::PassAnswers> {
            match *self {}
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn step_into(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _seat: usize,
            _first: usize,
            _tokens: &[u32],
            _chunk: usize,
            _into: &mut [u8],
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn image_side(&self) -> Option<(usize, u32)> {
            match *self {}
        }
        pub(crate) const fn images_ride_any_pass(&self) -> bool {
            match *self {}
        }
        pub(crate) fn image_cursor(&self, _seat: usize) -> tenta_schedule::image_rows::ImageCursor {
            match *self {}
        }
        pub(crate) fn tower_facts(&self) -> Option<(usize, usize)> {
            match *self {}
        }
        pub(crate) fn tower_windows(
            &self,
            _seat: usize,
        ) -> Option<(usize, Vec<tenta_schedule::image_rows::WindowGrid>)> {
            match *self {}
        }
        pub(crate) fn tower_row_bytes(
            &self,
            _seat: usize,
            _start: usize,
            _count: usize,
        ) -> Option<Vec<u8>> {
            match *self {}
        }
        pub(crate) fn tower_busy(&self) -> bool {
            match *self {}
        }
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn step_into_images(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _seat: usize,
            _first: usize,
            _tokens: &[u32],
            _chunk: usize,
            _into: &mut [u8],
            _images: &super::ImageCall<'_>,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn step_from_images(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _seat: usize,
            _first: usize,
            _tokens: &[u32],
            _chunk: usize,
            _images: &super::ImageCall<'_>,
            _pick: super::Pick,
        ) -> crate::refusal::AppleResult<super::PassAnswers> {
            match *self {}
        }
        pub(crate) fn cross_region(&self) -> tenta_device::plugin::repr::CrossRegionRepr {
            match *self {}
        }
        pub(crate) fn encode_features(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _seat: usize,
            _window: &tenta_device::plugin::repr::FeatureWindowInput<'_>,
        ) -> crate::refusal::AppleResult<usize> {
            match *self {}
        }
        pub(crate) fn drop_cross(&mut self, _seat: usize) -> crate::refusal::AppleResult<()> {
            match *self {}
        }
        pub(crate) fn budget_mapped(&self) -> Option<u64> {
            match *self {}
        }
        pub(crate) fn admit_generation(&self) -> crate::refusal::AppleResult<()> {
            match *self {}
        }
        pub(crate) fn encode_window(&self) -> usize {
            match *self {}
        }
        pub(crate) fn hidden(&self) -> crate::refusal::AppleResult<usize> {
            match *self {}
        }
        pub(crate) fn check_encode(
            &self,
            _seat: usize,
            _tokens: &[u32],
            _output: u32,
            _selected: &[u32],
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }
        pub(crate) fn encode(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _seat: usize,
            _tokens: &[u32],
            _output: u32,
            _selected: &[u32],
        ) -> crate::refusal::AppleResult<Vec<f32>> {
            match *self {}
        }

        pub(crate) const fn lays_out_first(&self) -> bool {
            match *self {}
        }

        pub(crate) fn pack_rows(&self, _window: usize) -> usize {
            match *self {}
        }

        pub(crate) fn packs(&self, _length: usize) -> bool {
            match *self {}
        }

        pub(crate) fn encode_packed(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _seat: usize,
            _inputs: &[&[u32]],
            _output: u32,
            _selected: &[&[u32]],
        ) -> crate::refusal::AppleResult<Vec<Vec<f32>>> {
            match *self {}
        }

        pub(crate) fn vocabulary(&self) -> usize {
            match *self {}
        }

        pub(crate) fn voice_facts(
            &self,
        ) -> crate::refusal::AppleResult<crate::model_load::VoiceFacts> {
            match *self {}
        }

        pub(crate) fn speech_patches_info(
            &self,
        ) -> crate::refusal::AppleResult<tenta_device::plugin::repr::SpeechPatchesInfoRepr>
        {
            match *self {}
        }

        pub(crate) fn encode_reference(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _samples: &[f32],
        ) -> crate::refusal::AppleResult<Vec<f32>> {
            match *self {}
        }

        pub(crate) fn prefill_speech(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _rows: &[tenta_device::plugin::repr::SpeechPrefillRow],
        ) -> crate::refusal::AppleResult<Vec<tenta_device::plugin::repr::SpeechPrefillAnswerRepr>>
        {
            match *self {}
        }

        pub(crate) fn step_speech_rows(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _rows: &[tenta_device::plugin::repr::SpeechStepRow],
            _destinations: &mut [&mut [f32]],
        ) -> crate::refusal::AppleResult<Vec<tenta_device::plugin::repr::SpeechStepAnswerRepr>>
        {
            match *self {}
        }

        pub(crate) fn synthesize_voice(
            &mut self,
            _device: &PlatformDevice,
            _ids: &[u32],
            _scales: [f32; 3],
            _seed: u64,
            _out: &mut [f32],
        ) -> crate::refusal::AppleResult<usize> {
            match *self {}
        }

        pub(crate) fn trim_released(
            &mut self,
            _device: &PlatformDevice,
        ) -> crate::refusal::AppleResult<Vec<(u32, u32)>> {
            match *self {}
        }

        pub(crate) fn refit_budget(&mut self) {
            match *self {}
        }

        pub(crate) fn seat_figures(
            &self,
            _seat: usize,
        ) -> crate::refusal::AppleResult<crate::placement::SeatFigures> {
            match *self {}
        }

        pub(crate) fn seat_count(&self) -> usize {
            match *self {}
        }

        pub(crate) fn pool_jobs_mut(&mut self) -> Option<&mut crate::pool_copies::PoolJobs> {
            match *self {}
        }

        pub(crate) fn store_figures(&self) -> (u64, u64, u64) {
            match *self {}
        }

        pub(crate) fn seat_on_disk(&self, _seat: usize) -> Option<crate::refusal::AppleRefusal> {
            match *self {}
        }

        pub(crate) fn settle_spill_jobs(
            &mut self,
            _device: &PlatformDevice,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn attach_disk_store(
            &mut self,
            _device: &PlatformDevice,
            _directory: &std::path::Path,
            _disk_bytes: u64,
            _sealed: bool,
            _rows: usize,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn shares_prefixes(&self) -> bool {
            match *self {}
        }

        pub(crate) fn gives_handles(&self) -> bool {
            match *self {}
        }

        pub(crate) fn folds_recurrence(&self) -> bool {
            match *self {}
        }

        pub(crate) fn snapshot_grid(&self) -> u64 {
            match *self {}
        }

        pub(crate) fn gives_snapshot(&self, _seat: usize, _positions: u64) -> bool {
            match *self {}
        }

        pub(crate) fn snapshots_in_pass(&self) -> bool {
            match *self {}
        }

        pub(crate) fn keep_snapshots(&mut self, _on: bool) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn take_kept_snapshot(
            &mut self,
            _seat: usize,
            _positions: usize,
        ) -> Option<PlatformBuffer> {
            match *self {}
        }

        pub(crate) fn standing_cut_exact(&self, _pass: usize) -> bool {
            match *self {}
        }

        pub(crate) fn snapshot_page_bytes(&self) -> usize {
            match *self {}
        }

        pub(crate) fn snapshot_state(
            &mut self,
            _seat: usize,
        ) -> crate::refusal::AppleResult<Vec<u8>> {
            match *self {}
        }

        pub(crate) fn snapshot_record_bytes(&self) -> Option<u64> {
            match *self {}
        }

        pub(crate) fn hold_snapshot_record(
            &mut self,
            _device: &PlatformDevice,
            _bytes: u64,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn release_snapshot_record(
            &mut self,
            _bytes: u64,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn budget_free_bytes(&self) -> Option<u64> {
            match *self {}
        }

        pub(crate) fn attach_state(
            &mut self,
            _device: &PlatformDevice,
            _seat: usize,
            _positions: usize,
            _blocks: &[u32],
            _page: &[u8],
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn share_prefix(
            &mut self,
            _seat: usize,
            _positions: usize,
        ) -> crate::refusal::AppleResult<Vec<u32>> {
            match *self {}
        }

        pub(crate) fn adopt_prefix(
            &mut self,
            _device: &PlatformDevice,
            _seat: usize,
            _positions: usize,
            _blocks: &[u32],
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn unshare_prefix(
            &mut self,
            _blocks: &[u32],
        ) -> crate::refusal::AppleResult<usize> {
            match *self {}
        }

        pub(crate) fn prefix_holding(
            &self,
            _blocks: &[u32],
            _charged: u64,
            _seat: usize,
        ) -> (usize, usize) {
            match *self {}
        }

        pub(crate) fn transfer_shape(
            &self,
        ) -> crate::refusal::AppleResult<crate::transfer_image::TransferShape> {
            match *self {}
        }

        pub(crate) fn read_prefix_kv(
            &self,
            _blocks: &[u32],
            _offset: usize,
            _destination: &mut [u8],
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn park_seat(
            &mut self,
            _seat: usize,
            _positions: usize,
        ) -> crate::refusal::AppleResult<
            Option<(
                crate::transfer_image::ImageBytes,
                Option<crate::transfer_image::ImageBytes>,
            )>,
        > {
            match *self {}
        }

        pub(crate) fn import_image(
            &mut self,
            _device: &PlatformDevice,
            _seat: usize,
            _positions: usize,
            _kv: &[u8],
            _page: Option<&[u8]>,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn seat_acquired(&self, _seat: usize) -> bool {
            match *self {}
        }

        pub(crate) fn seat_import_holds(
            &self,
            _seat: usize,
            _range: (usize, usize),
            _blocks: &[u32],
        ) -> crate::refusal::AppleResult<bool> {
            match *self {}
        }

        pub(crate) fn seat_range_blocks(
            &self,
            _seat: usize,
            _start: usize,
            _end: usize,
        ) -> crate::refusal::AppleResult<Option<Vec<u32>>> {
            match *self {}
        }

        pub(crate) fn read_seat_body(
            &mut self,
            _seat: usize,
            _blocks: &[u32],
            _offset: usize,
            _destination: &mut [u8],
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn write_seat_body(
            &mut self,
            _seat: usize,
            _blocks: &[u32],
            _offset: usize,
            _source: &[u8],
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn seat_stands_at(&self, _seat: usize, _start: usize) -> bool {
            match *self {}
        }

        pub(crate) fn begin_seat_import(
            &mut self,
            _device: &PlatformDevice,
            _seat: usize,
            _range: (usize, usize),
        ) -> crate::refusal::AppleResult<Result<Vec<u32>, u32>> {
            match *self {}
        }

        pub(crate) fn finish_seat_import(
            &mut self,
            _device: &PlatformDevice,
            _seat: usize,
            _range: (usize, usize),
            _blocks: &[u32],
        ) -> crate::refusal::AppleResult<bool> {
            match *self {}
        }

        pub(crate) fn abandon_seat_import(
            &mut self,
            _device: &PlatformDevice,
            _seat: usize,
            _range: (usize, usize),
            _blocks: &[u32],
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn back_batch(
            &mut self,
            _device: &PlatformDevice,
            _writes: &[(usize, usize, usize)],
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn admit_batch(
            &self,
            _reaches: &[(usize, usize)],
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn admit_import(
            &mut self,
            _device: &PlatformDevice,
            _reaches: &[(usize, usize)],
        ) -> crate::refusal::AppleResult<bool> {
            match *self {}
        }

        pub(crate) fn batch_room(
            &self,
            _reaches: &[(usize, usize)],
        ) -> crate::placement::BatchRoom {
            match *self {}
        }

        pub(crate) fn import_fit(&self, _image_blocks: u64) -> tenta_pool_runtime::ImportFit {
            match *self {}
        }

        pub(crate) fn reserve_seat(
            &mut self,
            _device: &PlatformDevice,
            _seat: usize,
            _positions: usize,
        ) -> crate::refusal::AppleResult<Option<(usize, usize)>> {
            match *self {}
        }

        pub(crate) fn truncate_seat(
            &mut self,
            _device: &PlatformDevice,
            _seat: usize,
            _positions: usize,
        ) -> crate::refusal::AppleResult<usize> {
            match *self {}
        }

        pub(crate) fn release_seat(
            &mut self,
            _device: &PlatformDevice,
            _seat: usize,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn acquire_seat(
            &mut self,
            _device: &PlatformDevice,
        ) -> crate::refusal::AppleResult<Result<usize, u32>> {
            match *self {}
        }

        pub(crate) fn retire_seat(
            &mut self,
            _device: &PlatformDevice,
            _seat: usize,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn seat_supply(&self) -> (u64, u64) {
            match *self {}
        }

        pub(crate) fn acquire_record_bytes(&self) -> u64 {
            match *self {}
        }

        pub(crate) fn chain_refusal(&self, _reaches: &[(usize, usize)]) -> Option<&'static str> {
            match *self {}
        }

        pub(crate) fn enqueue_chained(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _steps: &[(usize, usize, u32, Option<usize>)],
            _lane: usize,
        ) -> crate::refusal::AppleResult<ChainPass> {
            match *self {}
        }

        pub(crate) fn complete_chained(
            &mut self,
            _pass: ChainPass,
        ) -> crate::refusal::AppleResult<(Vec<[u32; 4]>, std::time::Duration)> {
            match *self {}
        }

        pub(crate) fn chains_completed(&mut self) {
            match *self {}
        }

        pub(crate) fn stage_side_rows_behind(
            &mut self,
            _lane: usize,
            _keys: &[Option<tenta_device::plugin::repr::SideRowKey>],
            _rows: &tenta_device::plugin::repr::StepSideRows,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn verify_pending(&self, _seat: usize) -> bool {
            match *self {}
        }

        pub(crate) fn pending_rows(&self, _seat: usize) -> Option<usize> {
            match *self {}
        }

        pub(crate) fn attach_drafter_shared(
            &mut self,
            _device: &PlatformDevice,
            _target: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _arena: &std::sync::Arc<tenta_pool_runtime::weights::StreamArena<PlatformBuffer>>,
            _image: (usize, usize),
            _declared: &crate::model_load::DrafterShape,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn detach_drafter(
            &mut self,
            _device: &PlatformDevice,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn can_draft(&self, _seat: usize) -> bool {
            match *self {}
        }

        pub(crate) fn drafter_went_idle(&self, _seat: usize) -> bool {
            match *self {}
        }

        pub(crate) fn note_prompt_end(&mut self, _seat: usize, _prompt_end: Option<usize>) {
            match *self {}
        }

        pub(crate) fn let_go_drafting(&mut self, _seat: usize) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) fn drafting_let_go(&self, _seat: usize) -> bool {
            match *self {}
        }

        pub(crate) fn set_prompt_rows(&mut self, _prompt: bool) {
            match *self {}
        }

        pub(crate) fn orders_rows_by_kind(&self) -> bool {
            match *self {}
        }

        pub(crate) fn decode_rows_ride(&self) -> bool {
            match *self {}
        }

        pub(crate) fn set_prompt_cut(&mut self, _budget: Option<std::time::Duration>) {
            match *self {}
        }

        pub(crate) fn set_prompt_run(&mut self, _run: bool) {
            match *self {}
        }

        pub(crate) fn takes_joined(
            &self,
            _seat: usize,
            _positions: &std::ops::Range<usize>,
            _end: usize,
        ) -> crate::refusal::AppleResult<bool> {
            match *self {}
        }

        pub(crate) fn set_wide_pass(
            &mut self,
            _rows: Option<u64>,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }

        pub(crate) const fn seat_prompt_word(&self) -> usize {
            match *self {}
        }

        pub(crate) fn wide_pass_rows(&self) -> Option<usize> {
            match *self {}
        }

        pub(crate) fn prompt_packing(&self) -> Option<crate::stream_program::PromptPacking> {
            match *self {}
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn step_wide(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _seat: usize,
            _first: usize,
            _tokens: &[u32],
            _chunk: usize,
            _pick: super::Pick,
        ) -> crate::refusal::AppleResult<super::PassAnswers> {
            match *self {}
        }

        pub(crate) fn step_prompts(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _runs: &[super::PackedPrompt<'_>],
        ) -> crate::refusal::AppleResult<super::PassAnswers> {
            match *self {}
        }

        pub(crate) fn draft_limit(&self) -> usize {
            match *self {}
        }

        pub(crate) fn draft_under(
            &mut self,
            _seat: usize,
            _params: Option<tenta_device::plugin::repr::SamplingParamsRepr>,
        ) {
            match *self {}
        }

        pub(crate) fn drawn_drafts(
            &self,
            _seat: usize,
            _anchor: u32,
            _tokens: &[u32],
            _out: &mut [tenta_device::plugin::repr::DraftProposalRepr],
        ) -> usize {
            match *self {}
        }

        pub(crate) fn draft_tokens(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _seat: usize,
            _last_token: u32,
            _depth: usize,
        ) -> crate::refusal::AppleResult<Vec<u32>> {
            match *self {}
        }

        pub(crate) fn step_batch(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _steps: &[(usize, usize, u32)],
            _chunk: usize,
            _picked: &[super::Pick],
        ) -> crate::refusal::AppleResult<super::PassAnswers> {
            match *self {}
        }

        pub(crate) fn verify_batch(
            &mut self,
            _device: &PlatformDevice,
            _arena: &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
            _runs: &[(usize, usize, &[u32])],
            _picked: &[super::Pick],
        ) -> crate::refusal::AppleResult<super::PassAnswers> {
            match *self {}
        }

        pub(crate) fn commit_verified(
            &mut self,
            _device: &PlatformDevice,
            _seat: usize,
            _kept: usize,
        ) -> crate::refusal::AppleResult<()> {
            match *self {}
        }
    }

    pub(crate) fn page_bytes() -> Option<u64> {
        None
    }

    /// No tower runs here, so none has a price.
    pub(crate) fn tower_working_set(
        _metadata: &tenta_execution_artifact::ResidentMetadata,
        _arena: u64,
        _exact: bool,
        _page: u64,
    ) -> crate::refusal::AppleResult<tenta_device::plugin::repr::WorkingSetRepr> {
        Err(crate::refusal::AppleRefusal::PlacementUnanswered(
            "no Metal device",
        ))
    }

    pub(crate) fn kernel_reserve_bytes() -> Option<u64> {
        None
    }

    pub(crate) fn wired_bytes() -> Option<u64> {
        None
    }

    pub(crate) fn process_footprint_bytes() -> Option<u64> {
        None
    }

    pub(crate) fn device_allocated_bytes() -> Option<u64> {
        None
    }

    pub(crate) fn os_page_counts() -> Option<crate::placement::OsPageCounts> {
        None
    }

    pub(crate) fn kernel_release() -> Option<String> {
        None
    }
}
