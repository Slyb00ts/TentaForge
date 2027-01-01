// =============================================================================
// File: nano/on_device/picks.rs
// Description: What the device does between two passes of NemoChonk Nano's prediction head: it finds the token a readout
//              proposes and lays the head's next row of it, so a whole draft is one command buffer.
// Example: for step in picks.tokens((&tiles, arena), slots, (at, rows)) { encode(&mut batch, step)?; }
// =============================================================================

//! Every proposed token is verified by the target. For sidecars, a coarse copy of the output
//! matrix supplies the best candidates in every [`POOL`] tokens ([`tenta_quant::coarse_rows`]).
//! The embedded head reads every BF16 row of the target instead, reducing scores and softmax mass.
//!
//! **A draft ends where the head is unsure** ([`tenta_pool_runtime::head_chance`]). The device reads the rule behind each pass and
//! takes the later passes back; the host reads the same shares and says which tokens are proposed.

use tenta_pool_runtime::head_chance::{DraftChance, DraftStep, HOLDS, LEAST_CHANCE, NEXT_HOLDS};
use tenta_pool_runtime::head_drafts::HeadTokens;
use tenta_quant::coarse_rows::{self, KEPT, POOL};

use crate::device::{
    MetalBatch, MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView,
    MetalViewMut,
};
use crate::error::MetalError;
use crate::nano_price::{
    DRAFT_LAUNCHES, DRAFT_PASSES, HEAD_BESIDE, MODEL_WIDTH, PROMPT_TOLD_AT, STEP_ROWS, VOCABULARY,
    wide, wide_bytes,
};
use crate::refusal::AppleResult;

use super::super::embed::Embedding;
use super::super::plan::NanoPlace;
use super::super::products::NanoTiles;
use super::{Build, ahead, build};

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

/// The words of a share no pass has laid.
const NOT_RUN: f32 = -1.;
/// The words of the kernel's `NanoEnds`.
const END_WORDS: usize = 8 + 2 * HOLDS.len();

/// The slots a draft writes beside a pass's, in this order behind them: the planes, the candidates and the chosen tokens, the
/// words of a draft behind a verify ([`ahead`]), that verify's readouts, the candidates' products, how sure the head was of each
/// token, and last of a set the grids of the passes behind the first.
#[derive(Clone, Copy)]
pub(super) struct PickSlots {
    planes: usize,
    candidates: usize,
    chosen: usize,
    pub(super) ahead: usize,
    aside: usize,
    scores: usize,
    shares: usize,
    grids: usize,
}

/// Which tokens the head's next rows are of: those the host tells, those pass `.0` of a draft proposed, or the target's own behind
/// the rows of a verify. **Every row is joined with its readout here**, so it is the same row whoever names it.
#[derive(Clone, Copy)]
pub(super) enum Proposed {
    Told,
    Pass(usize),
    Verify,
}

impl PickSlots {
    /// The chosen tokens among a draft's own buffers, the words of one behind a verify, and the verify's readouts.
    pub(super) const CHOSEN: usize = 2;
    pub(super) const AHEAD: usize = 3;
    pub(super) const ASIDE: usize = 4;
    const SHARES: usize = 6;

    pub(super) const fn behind(first: usize) -> Self {
        Self {
            planes: first,
            candidates: first + 1,
            chosen: first + Self::CHOSEN,
            ahead: first + Self::AHEAD,
            aside: first + Self::ASIDE,
            scores: first + 5,
            shares: first + Self::SHARES,
            grids: first + 7,
        }
    }

    /// Makes the draft's own buffers ready for a draft: no token chosen, no share laid, and every draft certain so far.
    pub(super) fn clear(own: &mut [MetalBuffer]) {
        own[Self::CHOSEN].as_bytes_mut().fill(0);
        let words = own[Self::SHARES].as_bytes_mut().as_chunks_mut::<4>().0;
        let (shares, behind) = words.split_at_mut(DRAFT_PASSES * STEP_ROWS);
        let (chances, counts) = behind.split_at_mut(STEP_ROWS);
        shares.fill(NOT_RUN.to_le_bytes());
        chances.fill(1_f32.to_le_bytes());
        counts.fill([0; 4]);
    }

    /// The launches of pass `step` of a draft, one behind the first, which the pass before it may take back.
    pub(super) const fn gate(self, step: usize) -> PassGate {
        let each = DRAFT_LAUNCHES * 12;
        PassGate {
            slot: self.grids,
            next: step * each,
            end: (step + 1) * each,
        }
    }
}

/// Where the grids of one pass of a draft lie, one behind another.
pub(super) struct PassGate {
    slot: usize,
    next: usize,
    end: usize,
}

impl PassGate {
    /// Encodes one step of its pass, as [`super::encode`] does.
    pub(super) fn encode<'s>(
        &mut self,
        batch: &mut MetalBatch<'s>,
        step: impl IntoIterator<Item = Build<'s>>,
    ) -> Result<(), MetalError> {
        let apart = crate::device::profiling();
        step.into_iter().enumerate().try_for_each(|(at, dispatch)| {
            if self.next == self.end {
                return Err(MetalError::InvalidShape {
                    kernel: "nano_pick_ends",
                    reason: format!("a pass of a draft of more than {DRAFT_LAUNCHES} launches"),
                });
            }
            let own = (self.slot, self.next);
            self.next += 12;
            batch.encode_gated(at > 0 && !apart, own, dispatch)
        })
    }
}

/// The compiled steps between two passes, and what they read.
pub(super) struct NanoPicks {
    first: MetalPipeline,
    second: MetalPipeline,
    third: MetalPipeline,
    rows: MetalPipeline,
    prompt: MetalPipeline,
    ends: MetalPipeline,
    lay: MetalPipeline,
    aside: MetalPipeline,
    /// The sidecar path alone builds a coarse copy of the output matrix.
    bands: Option<MetalBuffer>,
    /// The gains of the embedding's norm and of the readout's.
    gains: MetalBuffer,
    output: NanoPlace,
    embedding: NanoPlace,
    suppressed: Vec<u32>,
    /// The least chance a token is worth a pass at; a test that reads the head itself lays none.
    pub(super) least: f32,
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
        embedded: bool,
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
        let (first, second, third, bands) = if embedded {
            if [output, embedding].into_iter().any(|matrix| {
                matrix.code != 30
                    || matrix.width != MODEL_WIDTH
                    || matrix.stride != 2 * MODEL_WIDTH
                    || matrix.rows != VOCABULARY
            }) {
                return Err(refused(
                    "the embedded head needs the complete BF16 input and output matrices"
                        .to_owned(),
                )
                .into());
            }
            (
                made("nano_pick_vocabulary", output.code, 256)?,
                made("nano_pick_blocks", 0, 32)?,
                made("nano_pick_result", 0, 32)?,
                None,
            )
        } else {
            let stored = Embedding::new(output, "output.weight")?;
            let decode = |row: usize, out: &mut [f32]| {
                out.copy_from_slice(&stored.row(arena.as_bytes(), row as u32)?);
                Some(())
            };
            let shape = [output.rows, MODEL_WIDTH];
            let mut bands = device.allocate(coarse_rows::bytes(shape[0], shape[1]))?;
            coarse_rows::lay(shape, decode, bands.as_bytes_mut())
                .ok_or_else(|| refused("the output matrix has no coarse copy".to_owned()))?;
            (
                made("nano_pick_planes", 0, 32)?,
                made("nano_pick_coarse", 0, 32)?,
                made("nano_pick_fine", output.code, 32)?,
                Some(bands),
            )
        };
        let mut kept = device.allocate(HEAD_BESIDE[1])?;
        let values = gains.iter().flatten().map(|value| value.to_bits());
        kept.write(&super::super::words(values))?;
        Ok(Self {
            first,
            second,
            third,
            rows: made("nano_pick_rows", embedding.code, 128)?,
            prompt: made("nano_join_prompt", embedding.code, 128)?,
            ends: made("nano_pick_ends", 0, 32)?,
            lay: made("nano_lay_ahead", 0, 1)?,
            aside: made("nano_lay_aside", 0, 128)?,
            bands,
            gains: kept,
            output,
            embedding,
            suppressed: suppressed.to_vec(),
            least: LEAST_CHANCE,
        })
    }

    /// The buffers [`PickSlots`] names.
    ///
    /// # Errors
    ///
    /// A device without the room.
    pub(super) fn room(
        device: &MetalDevice,
        embedded: bool,
    ) -> Result<Vec<MetalBuffer>, MetalError> {
        let sizes = crate::nano_price::head_buffers(embedded)[2..10].iter();
        let room = sizes.map(|&own| device.allocate(own));
        let mut room = room.collect::<Result<Vec<_>, _>>()?;
        // behind a pass of the head every row has its own readout
        let own = super::super::words(0..STEP_ROWS as u32);
        room[PickSlots::AHEAD].as_bytes_mut()[..own.len()].copy_from_slice(&own);
        Ok(room)
    }

    /// Whether the embedding has a row of `token`.
    pub(super) const fn names(&self, token: u32) -> bool {
        (token as usize) < self.embedding.rows
    }

    /// Candidates of one readout.
    fn candidates(&self) -> usize {
        if self.bands.is_none() {
            self.output.rows
        } else {
            coarse_rows::count(self.output.rows)
        }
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

    /// Score all original BF16 rows, combine their masses in 1,024-token tiles, then
    /// write the winning token and probability. Keep the three launch slots of a pass.
    fn vocabulary<'s>(
        &'s self,
        arena: &'s MetalBuffer,
        own: PickSlots,
        at: usize,
        rows: usize,
    ) -> [Vec<Build<'s>>; 3] {
        [
            vec![build(move |set| {
                let ([readouts], [blocks]) = set.slots([wide::INPUT_HALF], [own.planes])?;
                Ok(MetalDispatch::checked(
                    &self.first,
                    vec![
                        MetalBinding::ReadAt(self.output.view(arena)?),
                        MetalBinding::Read(readouts),
                        MetalBinding::Write(blocks),
                        self.words(self.output),
                    ],
                    [self.output.rows / 32, rows, 1],
                    [256, 1, 1],
                ))
            })],
            vec![build(move |set| {
                let ([blocks], [tiles]) = set.slots([own.planes], [own.candidates])?;
                Ok(MetalDispatch::checked(
                    &self.second,
                    vec![
                        MetalBinding::Read(blocks),
                        MetalBinding::Write(tiles),
                        self.words(self.output),
                    ],
                    [self.output.rows / 1024, rows, 1],
                    [32, 1, 1],
                ))
            })],
            vec![build(move |set| {
                let ([tiles], [chosen, scores]) =
                    set.slots([own.candidates], [own.chosen, own.scores])?;
                Ok(MetalDispatch::checked(
                    &self.third,
                    vec![
                        MetalBinding::Read(tiles),
                        MetalBinding::WriteAt(MetalViewMut::new(
                            chosen,
                            at * STEP_ROWS * 8,
                            STEP_ROWS * 8,
                        )?),
                        MetalBinding::Write(scores),
                        self.words(self.output),
                    ],
                    [rows, 1, 1],
                    [32, 1, 1],
                ))
            })],
        ]
    }

    /// **The tokens that the first `rows` rows of INPUT_HALF propose**, as those of pass `at` of a draft, in steps.
    pub(super) fn tokens<'s>(
        &'s self,
        (tiles, arena): (&'s NanoTiles, &'s MetalBuffer),
        own: PickSlots,
        (at, rows): (usize, usize),
    ) -> [Vec<Build<'s>>; 3] {
        let Some(bands) = &self.bands else {
            return self.vocabulary(arena, own, at, rows);
        };
        [
            vec![build(move |set| {
                let ([readouts], [planes]) = set.slots([wide::INPUT_HALF], [own.planes])?;
                Ok(MetalDispatch::checked(
                    &self.first,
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
                    &self.second,
                    vec![
                        MetalBinding::Read(bands),
                        MetalBinding::Read(planes),
                        MetalBinding::Write(candidates),
                        self.words(self.output),
                    ],
                    [self.candidates() / KEPT, rows, 1],
                    [32, 1, 1],
                ))
            })],
            vec![build(move |set| {
                let ([readouts, candidates], [chosen, scores]) =
                    set.slots([wide::INPUT_HALF, own.candidates], [own.chosen, own.scores])?;
                let mut bindings = vec![
                    MetalBinding::ReadAt(self.output.view(arena)?),
                    MetalBinding::Read(readouts),
                    MetalBinding::Read(candidates),
                    MetalBinding::WriteAt(MetalViewMut::new(
                        chosen,
                        at * STEP_ROWS * 8,
                        STEP_ROWS * 8,
                    )?),
                    MetalBinding::Write(scores),
                    self.words(self.output),
                ];
                bindings.extend(tiles.book(self.output.code).map(MetalBinding::Read));
                Ok(MetalDispatch::checked(
                    &self.third,
                    bindings,
                    [self.candidates() / 4, rows, 1],
                    [32, 1, 1],
                ))
            })],
        ]
    }

    /// **How sure the head was of the `rows` tokens of pass `at` of a draft of `passes`**, and the end of the draft where none of
    /// the first `next` rows, those of the pass behind it, is worth another token.
    pub(super) fn ends(
        &self,
        own: PickSlots,
        (at, passes): (usize, usize),
        (rows, next): (usize, usize),
    ) -> Vec<Build<'_>> {
        vec![build(move |set| {
            let ([scores], [shares, grids, listed]) =
                set.slots([own.scores], [own.shares, own.grids, wide::GRIDS])?;
            let each = DRAFT_LAUNCHES * 3;
            let mut words = [0; END_WORDS];
            words[..8].copy_from_slice(&[
                if self.bands.is_none() {
                    1
                } else {
                    self.candidates() as u32
                },
                at as u32,
                next as u32,
                ((at + 1) * each) as u32,
                ((passes - 1 - at) * each) as u32,
                (listed.byte_len().min(wide_bytes(wide::GRIDS)) / 4) as u32,
                self.least.to_bits(),
                NEXT_HOLDS.to_bits(),
            ]);
            let holds = HOLDS.iter().flat_map(|own| [own.0, own.1]);
            for (word, own) in words[8..].iter_mut().zip(holds) {
                *word = own.to_bits();
            }
            Ok(MetalDispatch::checked(
                &self.ends,
                vec![
                    MetalBinding::Read(scores),
                    MetalBinding::Write(shares),
                    MetalBinding::Write(grids),
                    MetalBinding::Write(listed),
                    MetalBinding::Inline(super::super::words(words)),
                ],
                [rows, 1, 1],
                [32, 1, 1],
            ))
        })]
    }

    /// **The head's next `rows` rows**, of the tokens `from` names, into the slot `joined`.
    pub(super) fn next<'s>(
        &'s self,
        (tiles, arena): (&'s NanoTiles, &'s MetalBuffer),
        own: PickSlots,
        (from, rows): (Proposed, usize),
        joined: usize,
    ) -> Vec<Build<'s>> {
        vec![build(move |set| {
            let ([readouts, chosen, laid], [joined]) =
                set.slots([wide::INPUT_HALF, own.chosen, own.ahead], [joined])?;
            let (tokens, order) = match from {
                Proposed::Told => (
                    MetalView::new(laid, ahead::TOLD, rows * 8)?,
                    MetalView::new(laid, 0, rows * 4)?,
                ),
                Proposed::Pass(at) => (
                    MetalView::new(chosen, at * STEP_ROWS * 8, STEP_ROWS * 8)?,
                    MetalView::new(laid, 0, rows * 4)?,
                ),
                Proposed::Verify => (
                    MetalView::new(laid, ahead::CHOSEN, rows * 8)?,
                    MetalView::new(laid, ahead::ORDER, rows * 4)?,
                ),
            };
            let mut bindings = vec![
                MetalBinding::ReadAt(self.embedding.view(arena)?),
                MetalBinding::Read(readouts),
                MetalBinding::ReadAt(tokens),
                MetalBinding::Read(&self.gains),
                MetalBinding::Write(joined),
                MetalBinding::ReadAt(order),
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

    /// **The `rows` rows of the prompts that the head stores**, from what the host tells of them and the pass's readouts into the slot
    /// `joined`, in FP16.
    pub(super) fn stores<'s>(
        &'s self,
        (tiles, arena): (&'s NanoTiles, &'s MetalBuffer),
        [told, readouts, joined]: [usize; 3],
        rows: usize,
    ) -> Vec<Build<'s>> {
        vec![build(move |set| {
            let ([told, readouts], [joined]) = set.slots([told, readouts], [joined])?;
            let mut bindings = vec![
                MetalBinding::ReadAt(self.embedding.view(arena)?),
                MetalBinding::Read(readouts),
                MetalBinding::ReadAt(MetalView::new(told, 0, PROMPT_TOLD_AT)?),
                MetalBinding::Read(&self.gains),
                MetalBinding::Write(joined),
                MetalBinding::ReadAt(MetalView::new(told, PROMPT_TOLD_AT, rows * 8)?),
                self.words(self.embedding),
            ];
            bindings.extend(tiles.book(self.embedding.code).map(MetalBinding::Read));
            Ok(MetalDispatch::checked(
                &self.prompt,
                bindings,
                [rows, 1, 1],
                [128, 1, 1],
            ))
        })]
    }

    /// **What the head reads behind a verify**, from the target's picks in slot `records`; `run` are the words of the kernel's
    /// `NanoAhead`.
    pub(super) fn lay(&self, own: PickSlots, records: usize, run: Vec<u8>) -> Vec<Build<'_>> {
        vec![build(move |set| {
            let ([picks], [status, laid]) = set.slots([records], [wide::STATUS, own.ahead])?;
            Ok(MetalDispatch::checked(
                &self.lay,
                vec![
                    MetalBinding::Read(picks),
                    MetalBinding::Write(status),
                    MetalBinding::Write(laid),
                    MetalBinding::Inline(run),
                ],
                [1, 1, 1],
                [1, 1, 1],
            ))
        })]
    }

    /// The readouts of a verify of `rows` rows, kept beside the head's.
    pub(super) fn aside(&self, own: PickSlots, rows: usize) -> Vec<Build<'_>> {
        vec![build(move |set| {
            let ([readouts], [aside]) = set.slots([wide::INPUT_HALF], [own.aside])?;
            Ok(MetalDispatch::checked(
                &self.aside,
                vec![MetalBinding::Read(readouts), MetalBinding::Write(aside)],
                [rows * MODEL_WIDTH / 4 / 128, 1, 1],
                [128, 1, 1],
            ))
        })]
    }
}

/// The token chosen in place `at` of the slot of the chosen ones, none where its row had no number or no pass ran.
pub(super) fn token(chosen: &[u8], at: usize) -> Option<u32> {
    let word = u64::from_le_bytes(*chosen.as_chunks::<8>().0.get(at)?);
    (word != 0).then_some(!(word as u32))
}

/// **What a draft of `wants` tokens proposes for the seat that asked `row`-th**, from the draft's own buffers: the tokens before the
/// head was unsure, by the shared rule, and whether a row without a number ended it.
pub(super) fn drafted(own: &[MetalBuffer], row: usize, wants: usize) -> HeadTokens {
    let shares = own[PickSlots::SHARES].as_bytes().as_chunks::<4>().0;
    let mut told = HeadTokens {
        tokens: Vec::with_capacity(wants),
        no_number: false,
    };
    let mut chance = DraftChance::default();
    for at in (0..wants).map(|pass| pass * STEP_ROWS + row) {
        let share = shares
            .get(at)
            .map_or(NOT_RUN, |own| f32::from_le_bytes(*own));
        // the device ended the draft before this pass
        if share == NOT_RUN {
            break;
        }
        let Some(token) = token(own[PickSlots::CHOSEN].as_bytes(), at) else {
            told.no_number = true;
            break;
        };
        let DraftStep { verified, goes_on } = chance.takes(share);
        if verified {
            told.tokens.push(token);
        }
        if !goes_on {
            break;
        }
    }
    told
}

const _: () = {
    // the kernel's own words
    assert!(DRAFT_PASSES == 5 && STEP_ROWS == 32 && HOLDS.len() == 15);
};

#[cfg(test)]
#[path = "picks_device_tests.rs"]
mod device_tests;
