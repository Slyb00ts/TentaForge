// =============================================================================
// File: kernels/picks.rs
// Description: The host side of the picks of a pass's rows of logits (`picks.metal`): the tokens no pick answers, the greedy
//              pick, the soft-cap of a sampled row and its draw, compiled with a kernel set or alone.
// Example: let picks = PickKernels::compile(&device)?; batch.encode(|set| picks.pick_rows_f32(shape, &logits, &rows, &mut records))?;
// =============================================================================

use super::{
    KernelInput, KernelOutput, MetalBinding, MetalDevice, MetalDispatch, MetalError, MetalPipeline,
    at_least, fixed_threads, words,
};
use crate::shape::{PickShape, SampleShape};

/// The source of the picks, which [`super::KERNEL_SOURCE`] begins with.
pub(super) const PICK_SOURCE: &str = include_str!("../picks.metal");
/// `PICK_THREADS` in the source: the one threadgroup width of a picked row. A device whose pick
/// pipeline cannot run it is refused when the kernels are compiled (`selftest::picks`).
pub(crate) const PICK_THREADS: usize = 1024;
/// `SAMPLE_THREADS` in the source: the one threadgroup width of a sampled row. The definition's draw order has
/// `SAMPLED_DRAW_LANES` (256) lanes; a lane's weight is the sum of its four threads'.
const SAMPLE_THREADS: usize = 1024;

/// **The compiled picks**, which every engine that answers a decoder's rows reads.
pub(crate) struct PickKernels {
    mask: MetalPipeline,
    pick: MetalPipeline,
    sample: MetalPipeline,
    soft_cap: MetalPipeline,
}

impl PickKernels {
    /// The picks of a library that begins with [`PICK_SOURCE`].
    pub(super) fn of(
        pipeline: impl Fn(&str) -> Result<MetalPipeline, MetalError>,
    ) -> Result<Self, MetalError> {
        Ok(Self {
            mask: pipeline("dflash_mask_words_f32")?,
            pick: pipeline("pick_rows_f32")?,
            sample: pipeline("sample_rows_f32")?,
            soft_cap: pipeline("soft_cap_rows_f32")?,
        })
    }

    /// **Compiles the picks alone**, and holds them to their known answers.
    ///
    /// # Errors
    ///
    /// A device that compiles no such kernel, or picks another token than the rule.
    pub(crate) fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        let library = device.compile(PICK_SOURCE)?;
        let own = Self::of(|name| device.pipeline(&library, name))?;
        crate::selftest::picks(device, &own)?;
        Ok(own)
    }

    /// **The words a draft never proposes written out of the drafter head's logits** (`dflash_mask_words_f32`, ADR-0016
    /// amendment of 2026-12-16): of `rows` rows of `vocabulary` logits, each of the `count` words of `list` (`u32`, below
    /// `vocabulary`) becomes negative infinity, so the row's greedy pick never takes it; every other logit keeps its bits.
    /// NVIDIA's `dflash_mask_words_f32` over a window that holds the whole vocabulary, except that a listed logit that
    /// holds no number stays NaN: a row of nothing but NaN still names no token (`GreedyPickRepr::of_row`).
    pub(crate) fn dflash_mask_words_f32<'a>(
        &'a self,
        (rows, vocabulary, count): (u32, u32, u32),
        list: impl KernelInput<'a>,
        logits: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if rows == 0 || vocabulary == 0 || count == 0 {
            return Err(MetalError::InvalidShape {
                kernel: "dflash_mask_words_f32",
                reason: format!("{rows} rows of {vocabulary} logits, {count} words"),
            });
        }
        let logits_bytes = (rows as usize)
            .checked_mul(vocabulary as usize)
            .and_then(|elements| elements.checked_mul(4))
            .ok_or_else(|| MetalError::InvalidShape {
                kernel: "dflash_mask_words_f32",
                reason: format!("{rows} rows of {vocabulary} logits overflow a size"),
            })?;
        at_least("words", list.byte_len(), count as usize * 4)?;
        at_least("logits", logits.byte_len(), logits_bytes)?;
        let threads = 32.min(self.mask.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.mask,
            vec![
                logits.bind(),
                list.bind(),
                MetalBinding::Inline(words(&[count, vocabulary, rows])),
            ],
            [(count as usize).div_ceil(threads), rows as usize, 1],
            [threads, 1, 1],
        ))
    }

    /// **The greedy pick of each row `indices` names** (`GreedyPickRepr::of_row` of the row, the
    /// one rule): one threadgroup of [`PICK_THREADS`] threads a pick, whatever the number of picks,
    /// so a row's record has the same bits alone and among any others. `values` holds rows
    /// `shape.width()` wide; every index is checked against the rows `values` holds before the
    /// dispatch is made. Pick `p` writes `shape.record()`'s words at `p` of `output`.
    pub(crate) fn pick_rows_f32<'a>(
        &'a self,
        shape: PickShape,
        values: impl KernelInput<'a>,
        indices: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("indices", indices.byte_len(), shape.index_bytes())?;
        at_least("output", output.byte_len(), shape.output_bytes())?;
        let rows = values.byte_len() / shape.row_bytes();
        at_least("values", values.byte_len(), shape.row_bytes())?;
        let named = indices.host_bytes()[..shape.index_bytes()]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word));
        if let Some(index) = named.into_iter().find(|index| *index as usize >= rows) {
            return Err(MetalError::InvalidShape {
                kernel: "pick_rows_f32",
                reason: format!("row {index} is outside {rows} rows of values"),
            });
        }
        // `selftest::picks` refused, at compile, every device whose pipeline is narrower.
        debug_assert!(
            self.pick.max_threads_per_threadgroup() >= PICK_THREADS,
            "kernels whose pick pipeline is narrower than {PICK_THREADS} threads passed the \
             open-time self-test"
        );
        Ok(MetalDispatch::checked(
            &self.pick,
            vec![
                values.bind(),
                indices.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    shape.picks(),
                    shape.width(),
                    shape.record().words(),
                ])),
            ],
            [shape.picks() as usize, 1, 1],
            [PICK_THREADS, 1, 1],
        ))
    }

    /// **Caps the sampled rows of `shape` in place** (`soft_cap_rows_f32`, `tenta-soft-cap` v2): each pick's row of
    /// `values` by its record's soft-cap, bit for bit `tenta_numerics::tenta_soft_cap`; a record with no cap leaves its
    /// row as it is. The list and its records are [`Self::sample_rows_f32`]'s.
    pub(crate) fn soft_cap_rows_f32<'a>(
        &'a self,
        shape: SampleShape,
        values: impl KernelOutput<'a>,
        list: impl KernelInput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("list", list.byte_len(), shape.list_bytes())?;
        let rows = values.byte_len() / shape.row_bytes();
        at_least("values", values.byte_len(), shape.row_bytes())?;
        let first = shape.index_base() as usize * 4;
        let named = list.host_bytes()[first..first + shape.picks() as usize * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word));
        if let Some(index) = named.into_iter().find(|index| *index as usize >= rows) {
            return Err(MetalError::InvalidShape {
                kernel: "soft_cap_rows_f32",
                reason: format!("row {index} is outside {rows} rows of values"),
            });
        }
        Ok(MetalDispatch::checked(
            &self.soft_cap,
            vec![
                values.bind(),
                list.bind(),
                MetalBinding::Inline(words(&[
                    shape.picks(),
                    shape.width(),
                    shape.record_base(),
                    shape.index_base(),
                    shape.params_offset(),
                ])),
            ],
            [
                (shape.width() as usize).div_ceil(256),
                shape.picks() as usize,
                1,
            ],
            [fixed_threads(&self.soft_cap, 256)?, 1, 1],
        ))
    }

    /// **The sampled pick of each row `list` names** (`SampledPickRepr::of_row` of the row under its
    /// own parameters, ABI 45): one threadgroup of [`SAMPLE_THREADS`] threads a pick, whatever the
    /// number of picks, so a row's record has the same bits alone and among any others. `list` holds
    /// the row indices and, from `shape.params_offset()`, one `SampleParams` record
    /// ([`SAMPLE_PARAMS_BYTES`]) a pick; every index is checked against the rows `values` holds
    /// before the dispatch is made. Pick `p` writes its record at record `shape.record_base() + p`
    /// of `output`.
    pub(crate) fn sample_rows_f32<'a>(
        &'a self,
        shape: SampleShape,
        values: impl KernelInput<'a>,
        list: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("list", list.byte_len(), shape.list_bytes())?;
        at_least("output", output.byte_len(), shape.output_bytes())?;
        let rows = values.byte_len() / shape.row_bytes();
        at_least("values", values.byte_len(), shape.row_bytes())?;
        let first = shape.index_base() as usize * 4;
        let named = list.host_bytes()[first..first + shape.picks() as usize * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word));
        if let Some(index) = named.into_iter().find(|index| *index as usize >= rows) {
            return Err(MetalError::InvalidShape {
                kernel: "sample_rows_f32",
                reason: format!("row {index} is outside {rows} rows of values"),
            });
        }
        if self.sample.max_threads_per_threadgroup() < SAMPLE_THREADS {
            return Err(MetalError::InvalidShape {
                kernel: "sample_rows_f32",
                reason: format!(
                    "the pipeline allows {} threads and the draw order needs {SAMPLE_THREADS}",
                    self.sample.max_threads_per_threadgroup()
                ),
            });
        }
        Ok(MetalDispatch::checked(
            &self.sample,
            vec![
                values.bind(),
                list.bind(),
                output.bind(),
                MetalBinding::Inline(words(&[
                    shape.picks(),
                    shape.width(),
                    shape.record_base(),
                    shape.index_base(),
                    shape.params_offset(),
                ])),
            ],
            [shape.picks() as usize, 1, 1],
            [SAMPLE_THREADS, 1, 1],
        ))
    }

    /// The most threads a threadgroup of the pick pipeline may have on this device.
    pub(crate) fn pick_rows_threads(&self) -> usize {
        self.pick.max_threads_per_threadgroup()
    }
}
