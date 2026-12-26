// =============================================================================
// File: nano/rows.rs
// Description: The NemoChonk Nano kernels between products, a dispatch a call: the residual streams, the recurrent
//              block's convolution, rates and gate, or its whole recurrence, and the experts' sum.
// Example: let job = rows.read(count, streams, reading.mix, gain, site, [out, status])?;
// =============================================================================

use std::ops::Range;

use crate::device::{
    MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView, MetalViewMut,
};
use crate::error::MetalError;
use crate::nano_price::{
    CHANNELS, HISTORY_BYTES, LATENT_CHANNELS, MODEL_WIDTH, PROMPT_ROWS, RECURRENT_HEADS,
    ROUTE_PICKS, STREAMS, WAITING_BLOCK_BYTES, WAITING_RATES_AT, WAITING_ROWS,
};

use super::coded::CodedRows;
use super::plan::StreamsWrite;
use super::words;

/// Bytes of a hidden row.
const ROW: usize = MODEL_WIDTH * 4;

/// Refuses a buffer below what its kernel walks: `(argument, held, needed)`.
pub(super) fn hold(
    kernel: &'static str,
    ranges: &[(&'static str, usize, usize)],
) -> Result<(), MetalError> {
    match ranges.iter().find(|(_, held, needed)| held < needed) {
        None => Ok(()),
        Some((argument, held, needed)) => Err(MetalError::InvalidShape {
            kernel,
            reason: format!("{argument} holds {held} bytes of {needed}"),
        }),
    }
}

/// Some of the rows a slot holds, `bytes` each.
pub(super) fn rows_at(
    slot: &MetalBuffer,
    rows: Range<usize>,
    bytes: usize,
) -> Result<MetalView<'_>, MetalError> {
    MetalView::new(slot, rows.start * bytes, rows.len() * bytes)
}

/// [`rows_at`] to be written.
pub(super) fn rows_at_mut(
    slot: &mut MetalBuffer,
    rows: Range<usize>,
    bytes: usize,
) -> Result<MetalViewMut<'_>, MetalError> {
    MetalViewMut::new(slot, rows.start * bytes, rows.len() * bytes)
}

/// The words rows report to, one each.
pub(super) fn fault_words(
    status: &mut MetalBuffer,
    rows: Range<usize>,
) -> Result<MetalBinding<'_>, MetalError> {
    rows_at_mut(status, rows, 4).map(MetalBinding::WriteAt)
}

/// The rows of a pass a kernel is asked for.
pub(super) fn admit_rows(kernel: &'static str, rows: usize) -> Result<(), MetalError> {
    if (1..=PROMPT_ROWS).contains(&rows) {
        return Ok(());
    }
    Err(MetalError::InvalidShape {
        kernel,
        reason: format!("{rows} rows, a pass takes 1 to {PROMPT_ROWS}"),
    })
}

fn bits(values: impl IntoIterator<Item = f32>) -> impl Iterator<Item = u32> {
    values.into_iter().map(f32::to_bits)
}

/// **The rows of a seat that its state does not hold**, as one pass meets them: `waiting` of them run before the pass's
/// own, and the state takes the first `stored` of all. Those behind take their place, no more than
/// [`WAITING_ROWS`]. Their rates lie in plane `side` of the two, and the next ones' go to the other.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Waits {
    pub(super) waiting: usize,
    pub(super) stored: usize,
    pub(super) side: usize,
}

impl Waits {
    /// Whether a pass of `rows` rows of its own can run so.
    fn admit(self, kernel: &'static str, rows: usize) -> Result<(), MetalError> {
        let left = (self.waiting + rows).checked_sub(self.stored);
        if self.waiting <= WAITING_ROWS && left.is_some_and(|left| left <= WAITING_ROWS) {
            return Ok(());
        }
        Err(MetalError::InvalidShape {
            kernel,
            reason: format!("{self:?} before {rows} rows"),
        })
    }

    /// Recurrent block `at`'s channels of the waiting rows, or their rates.
    pub(super) fn channels(
        room: &mut MetalBuffer,
        at: usize,
    ) -> Result<MetalViewMut<'_>, MetalError> {
        MetalViewMut::new(room, at * WAITING_BLOCK_BYTES, WAITING_RATES_AT)
    }

    pub(super) fn rates(room: &mut MetalBuffer, at: usize) -> Result<MetalViewMut<'_>, MetalError> {
        let first = at * WAITING_BLOCK_BYTES + WAITING_RATES_AT;
        MetalViewMut::new(room, first, WAITING_BLOCK_BYTES - WAITING_RATES_AT)
    }

    /// Both of them.
    pub(super) fn block(room: &mut MetalBuffer, at: usize) -> Result<MetalViewMut<'_>, MetalError> {
        MetalViewMut::new(room, at * WAITING_BLOCK_BYTES, WAITING_BLOCK_BYTES)
    }
}

/// The rows a SIMD group of the convolution takes one behind another in a pass of more; to the same bits however many.
pub(super) const RUN: usize = 8;
/// The most rows, those that wait among them, that [`NanoRows::recurrence`] takes: it walks them one behind another.
pub(super) const WALKED: usize = 10;

/// What a recurrent block reads beside its rows, in the arena.
pub(super) struct Recurring<'a> {
    pub(super) convolution: MetalView<'a>,
    pub(super) bias: MetalView<'a>,
    pub(super) decay: MetalView<'a>,
    pub(super) norm: MetalView<'a>,
}

pub(super) struct NanoRows {
    read: MetalPipeline,
    write: MetalPipeline,
    write_sum: MetalPipeline,
    /// Without rows that wait, and with them.
    convolution: [MetalPipeline; 2],
    /// A pass of more than [`RUN`] rows, none of which waits.
    convolution_runs: MetalPipeline,
    rates: MetalPipeline,
    /// The convolution, the rates, the delta rule and the gate of a few rows, without rows that wait and with them.
    /// Then without the codes of the gated rows, and with them.
    recurrence: [[MetalPipeline; 2]; 2],
    /// In `f32`, or in FP16.
    gate: [MetalPipeline; 2],
    latent: MetalPipeline,
    keep: MetalPipeline,
}

impl NanoRows {
    /// # Errors
    ///
    /// A device that compiles no such kernel, or not at the threads its groups have.
    pub(super) fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        let library = device.compile(concat!(
            include_str!("../nano_correct.metal"),
            "\n",
            include_str!("../nano_math.metal"),
            "\n",
            include_str!("../nano_rows.metal")
        ))?;
        // a kernel shares its threadgroup rows among exactly these threads
        let kernel = |name: &str, constants: &[u32], threads: usize| {
            let pipeline = device.pipeline_with(&library, name, constants)?;
            let maximum = pipeline.max_threads_per_threadgroup();
            if maximum < threads {
                return Err(MetalError::InvalidThreadgroup {
                    requested: threads,
                    maximum,
                });
            }
            Ok(pipeline)
        };
        let recurrence = |waits| {
            let own = |codes| kernel("nano_recurrent_rows", &[0, waits, codes], 1024);
            Ok::<_, MetalError>([own(0)?, own(1)?])
        };
        Ok(Self {
            read: kernel("nano_read_rows", &[], 256)?,
            write: kernel("nano_write_rows", &[], 32)?,
            write_sum: kernel("nano_write_sum_rows", &[], 32)?,
            convolution: [
                kernel("nano_convolution_rows", &[0, 0], 32)?,
                kernel("nano_convolution_rows", &[0, 1], 32)?,
            ],
            convolution_runs: kernel("nano_convolution_runs", &[], 128)?,
            rates: kernel("nano_rates_rows", &[], 32)?,
            recurrence: [recurrence(0)?, recurrence(1)?],
            gate: [
                kernel("nano_gate_rows", &[0], 32)?,
                kernel("nano_gate_rows", &[1], 32)?,
            ],
            latent: kernel("nano_latent_rows", &[], 256)?,
            keep: kernel("nano_keep_state", &[], 256)?,
        })
    }

    /// Every row's three streams mixed into one, normalized and gained.
    pub(super) fn read<'a>(
        &'a self,
        rows: usize,
        streams: &'a MetalBuffer,
        mix: [f32; STREAMS],
        gain: MetalView<'a>,
        site: u32,
        [out, status]: [&'a mut MetalBuffer; 2],
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_read_rows";
        admit_rows(NAME, rows)?;
        hold(
            NAME,
            &[
                ("streams", streams.byte_len(), rows * STREAMS * ROW),
                ("gain", gain.byte_len(), ROW),
                ("out", out.byte_len(), rows * ROW),
                ("status", status.byte_len(), 4),
            ],
        )?;
        Ok(MetalDispatch::checked(
            &self.read,
            vec![
                MetalBinding::Read(streams),
                MetalBinding::ReadAt(gain),
                MetalBinding::Write(out),
                MetalBinding::Write(status),
                MetalBinding::Inline(words(bits(mix).chain([site]))),
            ],
            [rows, 1, 1],
            [256, 1, 1],
        ))
    }

    /// Every row's streams advance by its update, or by the sum of the shared branch and the experts.
    pub(super) fn write<'a>(
        &'a self,
        rows: usize,
        streams: &'a mut MetalBuffer,
        updates: &[&'a MetalBuffer],
        residual: StreamsWrite,
        site: u32,
        status: &'a mut MetalBuffer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_write_rows";
        admit_rows(NAME, rows)?;
        let pipeline = match updates {
            [_] => &self.write,
            [_, _] => &self.write_sum,
            _ => {
                return Err(MetalError::InvalidShape {
                    kernel: NAME,
                    reason: format!("{} updates of a row", updates.len()),
                });
            }
        };
        hold(
            NAME,
            &[
                ("streams", streams.byte_len(), rows * STREAMS * ROW),
                ("status", status.byte_len(), 4),
            ],
        )?;
        let mut bindings = vec![MetalBinding::Write(streams)];
        for &update in updates {
            hold(NAME, &[("update", update.byte_len(), rows * ROW)])?;
            bindings.push(MetalBinding::Read(update));
        }
        bindings.push(MetalBinding::Write(status));
        let coefficients = bits(residual.mix).chain(bits(residual.gain));
        bindings.push(MetalBinding::Inline(words(coefficients.chain([site]))));
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            [rows * MODEL_WIDTH / 128, 1, 1],
            [32, 1, 1],
        ))
    }

    /// The causal convolution over a seat's `rows` of `q`, `k` and `v`, each behind the one before it, answered from row
    /// `at` of `mixed` on. The seat's history advances by every row, or by those `waits` names, whose waiting ones run
    /// first and are answered in front of the others.
    pub(super) fn convolution<'a>(
        &'a self,
        rows: Range<usize>,
        [q, k, v]: [&'a MetalBuffer; 3],
        weights: MetalView<'a>,
        history: &'a mut MetalBuffer,
        (mixed, at): (&'a mut MetalBuffer, usize),
        waits: Option<(Waits, MetalViewMut<'a>)>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_convolution_rows";
        let own = waits.as_ref().map(|own| own.0);
        let (waiting, stored) = own.map_or((0, rows.len()), |own| (own.waiting, own.stored));
        let walked = waiting + rows.len();
        admit_rows(NAME, walked)?;
        hold(
            NAME,
            &[
                ("weights", weights.byte_len(), CHANNELS * 16),
                ("history", history.byte_len(), HISTORY_BYTES),
            ],
        )?;
        // a pass of no row of its own names one it does not read
        let read = rows.start..rows.end.max(rows.start + 1);
        let own =
            |side, width: usize| rows_at(side, read.clone(), width * 4).map(MetalBinding::ReadAt);
        let [q, k, v] = [own(q, 3072)?, own(k, 9216)?, own(v, 4608)?];
        let args = [rows.len(), waiting, stored].map(|word| word as u32);
        let mut bindings = vec![
            q,
            k,
            v,
            MetalBinding::ReadAt(weights),
            MetalBinding::Write(history),
            MetalBinding::WriteAt(rows_at_mut(mixed, at..at + walked, CHANNELS * 4)?),
            MetalBinding::Inline(words(args)),
        ];
        if waits.is_none() && walked > RUN {
            return Ok(MetalDispatch::checked(
                &self.convolution_runs,
                bindings,
                [CHANNELS / 512, walked.div_ceil(RUN), 1],
                [128, 1, 1],
            ));
        }
        let pipeline = &self.convolution[usize::from(waits.is_some())];
        if let Some((own, kept)) = waits {
            own.admit(NAME, rows.len())?;
            hold(NAME, &[("kept", kept.byte_len(), WAITING_RATES_AT)])?;
            bindings.push(MetalBinding::WriteAt(kept));
        }
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            [CHANNELS / 128, 1, 1],
            [32, 1, 1],
        ))
    }

    /// The log decays and the three gates of every head and row.
    pub(super) fn rates<'a>(
        &'a self,
        rows: usize,
        [alpha, beta]: [&'a MetalBuffer; 2],
        [bias, decay]: [MetalView<'a>; 2],
        out: &'a mut MetalBuffer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_rates_rows";
        admit_rows(NAME, rows)?;
        hold(
            NAME,
            &[
                ("alpha", alpha.byte_len(), rows * RECURRENT_HEADS * 4),
                ("beta", beta.byte_len(), rows * 3 * RECURRENT_HEADS * 4),
                ("bias", bias.byte_len(), RECURRENT_HEADS * 4),
                ("decay", decay.byte_len(), RECURRENT_HEADS * 4),
                ("rates", out.byte_len(), rows * 4 * RECURRENT_HEADS * 4),
            ],
        )?;
        Ok(MetalDispatch::checked(
            &self.rates,
            vec![
                MetalBinding::Read(alpha),
                MetalBinding::Read(beta),
                MetalBinding::ReadAt(bias),
                MetalBinding::ReadAt(decay),
                MetalBinding::Write(out),
            ],
            [rows * 4 * RECURRENT_HEADS / 32, 1, 1],
            [32, 1, 1],
        ))
    }

    /// **[`Self::convolution`], [`Self::rates`], the delta rule and [`Self::gate`] over a few `rows` of a seat in one step**, in
    /// `f32` and bit for bit: `inputs` are the rows' `q`, `k`, `v`, `alpha`, `beta` and gate, `state` the seat's matrix and its
    /// history.
    pub(super) fn recurrence<'a>(
        &'a self,
        rows: Range<usize>,
        inputs: [&'a MetalBuffer; 6],
        own: Recurring<'a>,
        [matrix, history]: [&'a mut MetalBuffer; 2],
        (out, codes): (&'a mut MetalBuffer, Option<(CodedRows, usize)>),
        waits: Option<(Waits, MetalViewMut<'a>)>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_recurrent_rows";
        const HEADS: usize = RECURRENT_HEADS;
        const PLANE: usize = WAITING_ROWS * 4 * HEADS;
        let Waits {
            waiting,
            stored,
            side,
        } = waits.as_ref().map_or(
            Waits {
                stored: rows.len(),
                ..Waits::default()
            },
            |own| own.0,
        );
        let walked = waiting + rows.len();
        if !(1..=WALKED).contains(&walked) {
            return Err(MetalError::InvalidShape {
                kernel: NAME,
                reason: format!("{walked} rows, a step takes 1 to {WALKED}"),
            });
        }
        hold(
            NAME,
            &[
                ("weights", own.convolution.byte_len(), CHANNELS * 16),
                ("bias", own.bias.byte_len(), HEADS * 4),
                ("decay", own.decay.byte_len(), HEADS * 4),
                ("gain", own.norm.byte_len(), HEADS * 64 * 4),
                ("history", history.byte_len(), HISTORY_BYTES),
                ("state", matrix.byte_len(), HEADS * 64 * 128 * 4),
                ("out", out.byte_len(), rows.end * HEADS * 64 * 4),
            ],
        )?;
        let coded = codes.map(|(own, to)| {
            own.beside((rows.end, HEADS * 64), (0, to), out.byte_len())
                .map(|places| places.map(|at| at as usize))
        });
        let [codes, sizes] = coded.transpose()?.unwrap_or_default();
        // a pass of no row of its own names one it does not read
        let read = rows.start..rows.end.max(rows.start + 1);
        let widths = [3072, 9216, 4608, HEADS, 3 * HEADS, HEADS * 64];
        let mut views = Vec::with_capacity(6);
        for (side, width) in inputs.into_iter().zip(widths) {
            views.push(MetalBinding::ReadAt(rows_at(
                side,
                read.clone(),
                width * 4,
            )?));
        }
        let gate = views.pop();
        let rates = views.split_off(3);
        let first = WAITING_RATES_AT / 4;
        let args = [
            rows.len(),
            waiting,
            stored,
            first + side * PLANE,
            first + (1 - side) * PLANE,
            rows.start,
            codes,
            sizes,
        ];
        let mut bindings = views;
        bindings.push(MetalBinding::ReadAt(own.convolution));
        bindings.push(MetalBinding::Write(history));
        bindings.extend(rates);
        bindings.push(MetalBinding::ReadAt(own.bias));
        bindings.push(MetalBinding::ReadAt(own.decay));
        bindings.push(MetalBinding::Write(matrix));
        bindings.extend(gate);
        bindings.push(MetalBinding::ReadAt(own.norm));
        // the pass's rows, for their codes lie behind all of them
        bindings.push(MetalBinding::Write(out));
        bindings.push(MetalBinding::Inline(words(args.map(|word| word as u32))));
        let pipeline = &self.recurrence[usize::from(waits.is_some())][usize::from(codes > 0)];
        if let Some((own, kept)) = waits {
            own.admit(NAME, rows.len())?;
            hold(NAME, &[("kept", kept.byte_len(), WAITING_BLOCK_BYTES)])?;
            bindings.push(MetalBinding::WriteAt(kept));
        }
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            [HEADS, 1, 1],
            [1024, 1, 1],
        ))
    }

    /// The gated row, a norm a head: in `f32`, or in FP16 where a `watch` is given for a value it does not hold.
    pub(super) fn gate<'a>(
        &'a self,
        rows: usize,
        [row, gate]: [&'a MetalBuffer; 2],
        gain: MetalView<'a>,
        out: &'a mut MetalBuffer,
        watch: Option<(&'a mut MetalBuffer, u32)>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_gate_rows";
        const WIDTH: usize = RECURRENT_HEADS * 64 * 4;
        admit_rows(NAME, rows)?;
        hold(
            NAME,
            &[
                ("row", row.byte_len(), rows * WIDTH),
                ("gate", gate.byte_len(), rows * WIDTH),
                ("gain", gain.byte_len(), WIDTH),
                (
                    "out",
                    out.byte_len(),
                    rows * WIDTH / if watch.is_some() { 2 } else { 1 },
                ),
            ],
        )?;
        let pipeline = &self.gate[usize::from(watch.is_some())];
        let mut bindings = vec![
            MetalBinding::Read(row),
            MetalBinding::Read(gate),
            MetalBinding::ReadAt(gain),
            MetalBinding::Write(out),
        ];
        if let Some((status, site)) = watch {
            bindings.push(fault_words(status, 0..rows)?);
            bindings.push(MetalBinding::Inline(words([site])));
        }
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            [rows * RECURRENT_HEADS, 1, 1],
            [32, 1, 1],
        ))
    }

    /// All of `state` into `page`, bit for bit.
    pub(super) fn keep<'a>(
        &'a self,
        state: &'a MetalBuffer,
        page: MetalViewMut<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_keep_state";
        let bytes = page.byte_len();
        hold(NAME, &[("state", state.byte_len(), bytes)])?;
        Ok(MetalDispatch::checked(
            &self.keep,
            vec![
                MetalBinding::Read(state),
                MetalBinding::WriteAt(page),
                MetalBinding::Inline(words([(bytes / 16) as u32])),
            ],
            [(bytes / 16).div_ceil(256), 1, 1],
            [256, 1, 1],
        ))
    }

    /// A row's ten reduced answers summed in its gate order by its weights, normalized and gained.
    pub(super) fn latent<'a>(
        &'a self,
        rows: usize,
        [reduced, weights]: [&'a MetalBuffer; 2],
        gain: MetalView<'a>,
        out: &'a mut MetalBuffer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const NAME: &str = "nano_latent_rows";
        admit_rows(NAME, rows)?;
        hold(
            NAME,
            &[
                (
                    "reduced",
                    reduced.byte_len(),
                    rows * ROUTE_PICKS * LATENT_CHANNELS * 4,
                ),
                ("weights", weights.byte_len(), rows * ROUTE_PICKS * 4),
                ("gain", gain.byte_len(), LATENT_CHANNELS * 4),
                ("out", out.byte_len(), rows * LATENT_CHANNELS * 4),
            ],
        )?;
        Ok(MetalDispatch::checked(
            &self.latent,
            vec![
                MetalBinding::Read(reduced),
                MetalBinding::Read(weights),
                MetalBinding::ReadAt(gain),
                MetalBinding::Write(out),
            ],
            [rows, 1, 1],
            [256, 1, 1],
        ))
    }
}
