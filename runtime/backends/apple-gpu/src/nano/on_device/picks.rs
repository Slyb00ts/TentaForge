// =============================================================================
// File: nano/on_device/picks.rs
// Description: What the device does between two passes of NemoChonk Nano's prediction head: it finds the token a readout
//              proposes and lays the head's next row of it, so a whole draft is one command buffer.
// Example: for step in picks.tokens((&tiles, arena), slots, (at, rows)) { encode(&mut batch, step)?; }
// =============================================================================

//! **A draft's token is the best of some candidates, not of the vocabulary.** The target verifies a draft, so a token missed
//! costs a draft and no text. The candidates are the best of every [`POOL`] tokens by a coarse copy of the output matrix
//! ([`tenta_quant::coarse_rows`]), an eighth of its bytes; their own products are whole ones.

use tenta_quant::coarse_rows::{self, KEPT, POOL};

use crate::device::{
    MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView, MetalViewMut,
};
use crate::error::MetalError;
use crate::nano_price::{HEAD_BESIDE, MODEL_WIDTH, STEP_ROWS, VOCABULARY, wide};
use crate::refusal::AppleResult;

use super::super::embed::Embedding;
use super::super::plan::NanoPlace;
use super::super::products::NanoTiles;
use super::{Build, build};

/// Words of 32 columns in a row.
const WORDS: usize = MODEL_WIDTH / 32;
/// Tokens a model may name that no pick answers.
const SUPPRESSED: usize = 16;
/// The words of the kernels' `NanoPick`.
const PICK_WORDS: usize = 5 + SUPPRESSED;

/// **What a head reads of its target**: its output matrix and its embedding, and the tokens no pick answers.
pub(in crate::nano) struct HeadTarget<'a> {
    pub(in crate::nano) arena: &'a MetalBuffer,
    pub(in crate::nano) output: NanoPlace,
    pub(in crate::nano) embedding: NanoPlace,
    pub(in crate::nano) suppressed: &'a [u32],
}

/// The slots a draft writes beside a pass's, in this order behind them: the planes, the candidates and the chosen tokens.
#[derive(Clone, Copy)]
pub(super) struct PickSlots {
    planes: usize,
    candidates: usize,
    chosen: usize,
}

impl PickSlots {
    /// The chosen tokens among a draft's own buffers.
    pub(super) const CHOSEN: usize = 2;

    pub(super) const fn behind(first: usize) -> Self {
        Self {
            planes: first,
            candidates: first + 1,
            chosen: first + Self::CHOSEN,
        }
    }
}

/// The compiled steps between two passes, and what they read.
pub(super) struct NanoPicks {
    planes: MetalPipeline,
    coarse: MetalPipeline,
    fine: MetalPipeline,
    rows: MetalPipeline,
    /// The coarse copy of the output matrix.
    bands: MetalBuffer,
    /// The gains of the embedding's norm and of the readout's.
    gains: MetalBuffer,
    output: NanoPlace,
    embedding: NanoPlace,
    suppressed: Vec<u32>,
}

impl NanoPicks {
    /// # Errors
    ///
    /// A device that compiles no such step or has no room for the copy, more suppressed tokens than a pick reads, or an
    /// output matrix whose rows the host does not decode.
    pub(super) fn compile(
        device: &MetalDevice,
        target: &HeadTarget<'_>,
        gains: &[Vec<f32>; 2],
    ) -> AppleResult<Self> {
        let &HeadTarget {
            arena,
            output,
            embedding,
            suppressed,
        } = target;
        let refused = |reason: String| MetalError::InvalidShape {
            kernel: "nano_pick",
            reason,
        };
        if suppressed.len() > SUPPRESSED {
            return Err(refused(format!("{} suppressed tokens", suppressed.len())).into());
        }
        // four candidates a SIMD group
        if output.rows > VOCABULARY || !output.rows.is_multiple_of(4 / KEPT * POOL) {
            return Err(refused(format!("{} tokens", output.rows)).into());
        }
        let source = concat!(
            include_str!("../../nano_tiles.metal"),
            "\n",
            include_str!("../../nano_draft.metal")
        );
        let library = device.compile(source)?;
        let made = |name: &str, code: u32, threads: usize| {
            let pipeline = device.pipeline_with(&library, name, &[code, 1, 1, 0])?;
            let maximum = pipeline.max_threads_per_threadgroup();
            if maximum < threads {
                return Err(MetalError::InvalidThreadgroup {
                    requested: threads,
                    maximum,
                });
            }
            Ok(pipeline)
        };
        let stored = Embedding::new(output, "output.weight")?;
        let decode = |row: usize, out: &mut [f32]| {
            out.copy_from_slice(&stored.row(arena.as_bytes(), row as u32)?);
            Some(())
        };
        let shape = [output.rows, MODEL_WIDTH];
        let mut bands = device.allocate(coarse_rows::bytes(shape[0], shape[1]))?;
        coarse_rows::lay(shape, decode, bands.as_bytes_mut())
            .ok_or_else(|| refused("the output matrix has no coarse copy".to_owned()))?;
        let mut kept = device.allocate(HEAD_BESIDE[1])?;
        let values = gains.iter().flatten().map(|value| value.to_bits());
        kept.write(&super::super::words(values))?;
        Ok(Self {
            planes: made("nano_pick_planes", 0, 32)?,
            coarse: made("nano_pick_coarse", 0, 32)?,
            fine: made("nano_pick_fine", output.code, 32)?,
            rows: made("nano_pick_rows", embedding.code, 128)?,
            bands,
            gains: kept,
            output,
            embedding,
            suppressed: suppressed.to_vec(),
        })
    }

    /// The buffers [`PickSlots`] names.
    ///
    /// # Errors
    ///
    /// A device without the room.
    pub(super) fn room(device: &MetalDevice) -> Result<Vec<MetalBuffer>, MetalError> {
        let sizes = HEAD_BESIDE[2..].iter();
        sizes.map(|&own| device.allocate(own)).collect()
    }

    /// Candidates of one readout.
    fn candidates(&self) -> usize {
        coarse_rows::count(self.output.rows)
    }

    fn words(&self, stored: NanoPlace) -> MetalBinding<'static> {
        let units = MODEL_WIDTH / 256;
        let mut words = [0; PICK_WORDS];
        words[..5].copy_from_slice(&[
            WORDS as u32,
            self.candidates() as u32,
            units as u32,
            (stored.stride / units) as u32,
            self.suppressed.len() as u32,
        ]);
        words[5..][..self.suppressed.len()].copy_from_slice(&self.suppressed);
        MetalBinding::Inline(super::super::words(words))
    }

    /// **The tokens that the first `rows` rows of INPUT_HALF propose**, as those of pass `at` of a draft, in steps.
    pub(super) fn tokens<'s>(
        &'s self,
        (tiles, arena): (&'s NanoTiles, &'s MetalBuffer),
        own: PickSlots,
        (at, rows): (usize, usize),
    ) -> [Vec<Build<'s>>; 3] {
        [
            vec![build(move |set| {
                let ([readouts], [planes]) = set.slots([wide::INPUT_HALF], [own.planes])?;
                Ok(MetalDispatch::checked(
                    &self.planes,
                    vec![
                        MetalBinding::Read(readouts),
                        MetalBinding::Write(planes),
                        self.words(self.output),
                    ],
                    [rows, 1, 1],
                    [32, 1, 1],
                ))
            })],
            vec![build(move |set| {
                let ([planes], [candidates]) = set.slots([own.planes], [own.candidates])?;
                Ok(MetalDispatch::checked(
                    &self.coarse,
                    vec![
                        MetalBinding::Read(&self.bands),
                        MetalBinding::Read(planes),
                        MetalBinding::Write(candidates),
                        self.words(self.output),
                    ],
                    [self.candidates() / KEPT, rows, 1],
                    [32, 1, 1],
                ))
            })],
            vec![build(move |set| {
                let ([readouts, candidates], [chosen]) =
                    set.slots([wide::INPUT_HALF, own.candidates], [own.chosen])?;
                let mut bindings = vec![
                    MetalBinding::ReadAt(self.output.view(arena)?),
                    MetalBinding::Read(readouts),
                    MetalBinding::Read(candidates),
                    MetalBinding::WriteAt(MetalViewMut::new(
                        chosen,
                        at * STEP_ROWS * 8,
                        STEP_ROWS * 8,
                    )?),
                    self.words(self.output),
                ];
                bindings.extend(tiles.book(self.output.code).map(MetalBinding::Read));
                Ok(MetalDispatch::checked(
                    &self.fine,
                    bindings,
                    [self.candidates() / 4, rows, 1],
                    [32, 1, 1],
                ))
            })],
        ]
    }

    /// **The head's next row of the first `rows` seats**, behind the tokens of pass `at`, into the slot `joined`.
    pub(super) fn next<'s>(
        &'s self,
        (tiles, arena): (&'s NanoTiles, &'s MetalBuffer),
        own: PickSlots,
        (at, rows): (usize, usize),
        joined: usize,
    ) -> Vec<Build<'s>> {
        vec![build(move |set| {
            let ([readouts, chosen], [joined]) =
                set.slots([wide::INPUT_HALF, own.chosen], [joined])?;
            let mut bindings = vec![
                MetalBinding::ReadAt(self.embedding.view(arena)?),
                MetalBinding::Read(readouts),
                MetalBinding::ReadAt(MetalView::new(chosen, at * STEP_ROWS * 8, STEP_ROWS * 8)?),
                MetalBinding::Read(&self.gains),
                MetalBinding::Write(joined),
                self.words(self.embedding),
            ];
            bindings.extend(tiles.book(self.embedding.code).map(MetalBinding::Read));
            Ok(MetalDispatch::checked(
                &self.rows,
                bindings,
                [rows, 1, 1],
                [128, 1, 1],
            ))
        })]
    }
}

/// **The tokens a draft of `depth` proposed for the seat that asked `row`-th**: those before the first that has no number.
pub(super) fn proposed(chosen: &[u8], row: usize, depth: usize) -> Vec<u32> {
    let words = chosen.as_chunks::<8>().0;
    let own = (0..depth).map_while(|at| {
        let word = u64::from_le_bytes(*words.get(at * STEP_ROWS + row)?);
        (word != 0).then_some(!(word as u32))
    });
    own.collect()
}

#[cfg(test)]
#[path = "picks_device_tests.rs"]
mod device_tests;
