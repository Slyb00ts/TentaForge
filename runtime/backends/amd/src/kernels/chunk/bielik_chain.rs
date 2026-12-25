// =============================================================================
// File: bielik_chain.rs
// Description: The chained step of the dense engine's Llama-family program (ABI 44 group 41): the layers, the final norm, the head and each row's pick in one pass, queued on the card behind the pass still running, its rows' tokens read on the card from that pass's picks (ChainIds), and collected while the next one runs.
// Example: engine.bielik_chained_submit(&tokens, &streams, &sources, &draws)?; let answer = engine.bielik_complete_chained()?;
// =============================================================================

use super::*;
use crate::kernels::schedule::{
    CHAIN_ROWS, CHAIN_SOURCE_NONE, ChainRefused, ChainedAnswer, chain_ids_dispatch,
};
use crate::kernels::selection::{PICK_RECORDS, SELECTION_PAGES};
use tenta_device::plugin::repr::SamplingParamsRepr;

/// Bytes of one chained lane's token area in `token_ids`: [`CHAIN_ROWS`] ids, then as many sources (the row of the
/// pass before whose pick a row reads, or [`CHAIN_SOURCE_NONE`]).
const CHAIN_IDS_LANE_BYTES: usize = 2 * CHAIN_ROWS * 4;

/// **What the chained lanes add to `token_ids`**, past the unchained pass's ids.
pub(super) const CHAIN_IDS_BYTES: usize = SELECTION_PAGES * CHAIN_IDS_LANE_BYTES;

/// Bytes of one chained lane's stream positions: sixteen a row of the widest chained pass.
const CHAIN_POSITIONS_LANE_BYTES: usize = CHAIN_ROWS * 16;

/// **What the chained lanes add to `step_positions`**, past the unchained pass's.
pub(super) const CHAIN_POSITIONS_BYTES: usize = SELECTION_PAGES * CHAIN_POSITIONS_LANE_BYTES;

/// **Where a pass writes its ids in `token_ids` and its stream positions in `step_positions`**: the unchained pass
/// (`None`) at the start of each, a chained pass on `lane` in that lane's own area past them, so the pass behind writes
/// nothing the pass on the card reads.
pub(super) const fn lane_areas(lane: Option<usize>) -> (usize, usize) {
    match lane {
        None => (0, 0),
        Some(lane) => (
            CHUNK_TOKENS * 4 + lane * CHAIN_IDS_LANE_BYTES,
            CHUNK_TOKENS * 16 + lane * CHAIN_POSITIONS_LANE_BYTES,
        ),
    }
}

/// **A chained pass on the card** (ABI 44 group 41): what [`NativePrefillEngine::bielik_complete_chained`] waits for
/// and reads — its submission and plan (which names a stop), its lane (and selection page), its rows, and the failure
/// of a pass ahead of it, which it shares.
pub(super) struct DenseChainedPass {
    submitted: crate::kernels::qwen::SubmittedPlan,
    plan: Vec<Dispatch>,
    lane: usize,
    /// One a row: the parameters its pick was drawn under (ABI 70), `None` a greedy pick.
    draws: Vec<Option<SamplingParamsRepr>>,
    vocabulary: usize,
    failed: Option<(io::ErrorKind, String)>,
}

impl NativePrefillEngine {
    /// **The chained passes of the Llama-family program on the card**: none for an engine that runs another program.
    pub(crate) fn bielik_chained_in_flight(&self) -> usize {
        match &self.program {
            ProgramPart::Bielik(part) => part.chained.len(),
            ProgramPart::Gemma4(_) | ProgramPart::Vox(_) => 0,
        }
    }

    /// **A chained pass's scans** (ABI 44 group 41): each real row's `F32ArgmaxPick` into selection page `page`, its
    /// word and record beside it, or its `F32SampledPick` where `draws` names the row's parameters (ABI 70). The word is
    /// `F32Argmax`'s, or `SampledPickRepr::of_row`'s, so a row answers the unchained step's token; the first scan waits
    /// for the head's product, the last for the scans between, which run together.
    pub(super) fn chained_scans(
        &mut self,
        page: usize,
        logits: u64,
        vocabulary: usize,
        real: usize,
        draws: &[Option<SamplingParamsRepr>],
    ) -> io::Result<Vec<Dispatch>> {
        let selection = &mut self.program.bielik_mut()?.working.selection;
        selection.set_page(page)?;
        let scans = (0..real)
            .map(|stream| {
                let record = selection.pick_va(stream).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "a chained row past the selection page's records",
                    )
                })?;
                let word = selection.va() + (stream * 4) as u64;
                let row = logits + (stream * vocabulary * 4) as u64;
                let (program, arguments) = match draws.get(stream) {
                    Some(Some(params)) => (
                        Program::F32SampledPick,
                        super::super::qwen::sampled_pick_arguments(
                            word, row, vocabulary, record, params,
                        ),
                    ),
                    _ => (
                        Program::F32ArgmaxPick,
                        super::super::qwen::argmax_pick_arguments(word, row, vocabulary, record),
                    ),
                };
                Ok(Dispatch {
                    program,
                    workgroups: 1,
                    barrier: stream == 0 || stream + 1 == real,
                    arguments,
                })
            })
            .collect();
        selection.set_page(0)?;
        scans
    }

    /// **Why a chained greedy step of `streams` cannot be queued on this engine now** (ABI 44 group 41), asked before
    /// anything moves; `None` when it can. Every answer is an ordinary `BUSY` with no effect: the host runs the round
    /// unchained. A chained pass is one whole card's pass of the resident program that ends in its picks, beside at most
    /// one other chained pass, read by no instrument and staging nothing between its layers.
    fn bielik_chain_refusal(&self, streams: &[BatchStream]) -> Option<&'static str> {
        let ProgramPart::Bielik(part) = &self.program else {
            return Some("this engine runs another program");
        };
        if part.resident.is_none() {
            return Some("no model is resident in this engine");
        }
        if self.stage.is_some() || self.tensor.is_some() || self.sharded || self.pipeline.is_some()
        {
            return Some("a stage of a span or a rank of a group chains no step");
        }
        if crate::diagnostics::on(crate::diagnostics::Instrument::LogitMargin) {
            return Some("the margin instrument reads every row a pass picks");
        }
        if let Some(reason) = self.runner.chain_refusal() {
            return Some(reason);
        }
        if part.weights.tiers().streamed_bytes() > 0 {
            return Some("a streamed weight tier is staged between passes");
        }
        if part.chained.len() >= SELECTION_PAGES {
            return Some("two chained steps are in flight on this engine");
        }
        let rows = streams.len();
        if rows == 0
            || rows > CHAIN_ROWS.min(PICK_RECORDS)
            || rows > self.sequences
            || Self::batch_width(rows).is_ok_and(|width| width > CHAIN_ROWS)
        {
            return Some("this engine cannot answer every row of the step as a pick now");
        }
        if let Some(staged) = self.pool.staged_seat()
            && streams
                .iter()
                .any(|stream| stream.region as usize == staged)
        {
            return Some("a staged seat's step reads the disk tier");
        }
        let reach: Vec<(usize, usize, usize)> = streams
            .iter()
            .map(|stream| {
                let position = stream.position as usize;
                (stream.region as usize, position, position + 1)
            })
            .collect();
        if self.pass_takes_room(&reach) {
            return Some("a step that makes its room on the card");
        }
        None
    }

    /// **Queues a greedy decode step of the Llama-family program behind the chained passes on the card** (ABI 44 group
    /// 41): `tokens[i]` on `streams[i]`, whose `sources[i]` is the row of the pass before it whose pick the row reads
    /// (`ChainIds` writes it into the row's id on the card) or [`CHAIN_SOURCE_NONE`] for the row's own token, and whose
    /// `draws[i]` are the parameters its token is drawn under on the card (ABI 70; `None` its greedy pick). The
    /// unchained step's admission, layers and head ([`Self::decode_batch`], then the head's pick), in one pass with
    /// `ChainIds` in front of it, on the runner's argument lane and the selection page after the newest pass's; the
    /// records are read by [`Self::bielik_complete_chained`].
    ///
    /// # Errors
    /// [`ChainRefused::Refused`] with nothing on the card (an ordinary `BUSY` among them), or [`ChainRefused::Failed`]
    /// when the submission failed.
    pub(crate) fn bielik_chained_submit(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        sources: &[u32],
        draws: &[Option<SamplingParamsRepr>],
    ) -> Result<(), ChainRefused> {
        let refused = |kind: io::ErrorKind, reason: &str| {
            ChainRefused::Refused(io::Error::new(kind, reason.to_owned()))
        };
        if tokens.len() != streams.len()
            || sources.len() != streams.len()
            || draws.len() != streams.len()
            || tokens.is_empty()
        {
            return Err(refused(
                io::ErrorKind::InvalidInput,
                "a chained step carries one token, one stream, one source and one draw a row",
            ));
        }
        if let Some(reason) = self.bielik_chain_refusal(streams) {
            return Err(refused(io::ErrorKind::ResourceBusy, reason));
        }
        let (previous, lane) = match self.program.bielik().map(|part| part.chained.back()) {
            Ok(Some(pass)) => (pass.draws.len(), (pass.lane + 1) % SELECTION_PAGES),
            _ => (0, 0),
        };
        if sources
            .iter()
            .any(|source| *source != CHAIN_SOURCE_NONE && *source as usize >= previous)
        {
            return Err(refused(
                io::ErrorKind::InvalidInput,
                "a chained row reads a row the pass before it does not have",
            ));
        }
        for stream in streams {
            self.admit_unfrozen(stream.region as usize, stream.position as usize)
                .map_err(ChainRefused::Refused)?;
        }
        let resident = self
            .program
            .bielik_mut()
            .map_err(ChainRefused::Refused)?
            .resident
            .take()
            .ok_or_else(|| refused(io::ErrorKind::Other, "no model is resident in this engine"))?;
        let planned = self
            .decode_rows_plan(
                &resident.layers,
                tokens,
                resident.embedding_offset,
                resident.embedding_row_bytes,
                streams,
                false,
                Some(lane),
            )
            .and_then(|mut planned| {
                let head =
                    self.output_head_plan(&resident.output_norm, resident.head, Some(lane), draws)?;
                planned.plan.extend(head);
                Ok(planned)
            });
        let vocabulary = resident.head.rows;
        if let Ok(part) = self.program.bielik_mut() {
            part.resident = Some(resident);
        }
        let DenseRowsPlan {
            mut plan,
            stepped,
            tensor,
            ..
        } = planned.map_err(ChainRefused::Refused)?;
        if tensor.is_some() {
            return Err(refused(
                io::ErrorKind::ResourceBusy,
                "a rank of a group chains no step",
            ));
        }
        // **a pass mapped through the stage window reads the disk tier layer by layer**: refused as `BUSY`
        if self
            .kv_stage
            .as_mut()
            .and_then(crate::kernels::schedule::kv_stage::KvStage::take_pass)
            .is_some()
        {
            return Err(refused(
                io::ErrorKind::ResourceBusy,
                "a staged seat's step reads the disk tier",
            ));
        }
        let (ids_at, _) = lane_areas(Some(lane));
        let part = self.program.bielik_mut().map_err(ChainRefused::Refused)?;
        let raw: Vec<u8> = sources
            .iter()
            .flat_map(|source| source.to_le_bytes())
            .collect();
        part.token_ids
            .write(ids_at + CHAIN_ROWS * 4, &raw)
            .map_err(ChainRefused::Refused)?;
        let ids = part.token_ids.va() + ids_at as u64;
        let selection = &part.working.selection;
        let opening = chain_ids_dispatch(
            ids,
            ids + (CHAIN_ROWS * 4) as u64,
            selection.page_va((lane + 1) % SELECTION_PAGES),
            selection.page_va(lane),
            tokens.len(),
            self.tokens,
            vocabulary,
        );
        plan.insert(0, opening);
        if let Some(first) = plan.get_mut(1) {
            first.barrier = true;
        }
        self.program.weights_mut().tiers_mut().submitting();
        let submitted = self
            .runner
            .submit_chained(&plan, lane)
            .map_err(ChainRefused::Failed)?;
        self.pool.note_stepped(&stepped);
        self.program
            .bielik_mut()
            .map_err(ChainRefused::Failed)?
            .chained
            .push_back(DenseChainedPass {
                submitted,
                plan,
                lane,
                draws: draws.to_vec(),
                vocabulary,
                failed: None,
            });
        Ok(())
    }

    /// **Whether the chained pass at `at` (zero the oldest) has completed**, without waiting; `true` where there is
    /// none.
    ///
    /// # Errors
    /// A signal that cannot be read.
    pub(crate) fn bielik_chained_done(&self, at: usize) -> io::Result<bool> {
        match &self.program {
            ProgramPart::Bielik(part) => match part.chained.get(at) {
                Some(pass) if pass.failed.is_none() => {
                    self.runner.chained_done(&pass.submitted, pass.lane)
                }
                _ => Ok(true),
            },
            ProgramPart::Gemma4(_) | ProgramPart::Vox(_) => Ok(true),
        }
    }

    /// **Waits for the oldest chained pass and reads its records** (ABI 44 group 41): the runner's own wait on its lane,
    /// then each row's selection word read through the one readback and its record held to the word and to its
    /// admission (a row of no number answers the no-token record, which vouches for the marker). A pass that failed fails
    /// every pass behind it.
    ///
    /// # Errors
    /// No pass on the card, a wait that fails, or a record that does not name its word.
    pub(crate) fn bielik_complete_chained(&mut self) -> io::Result<ChainedAnswer> {
        let pass = self
            .program
            .bielik_mut()?
            .chained
            .pop_front()
            .ok_or_else(|| io::Error::other("no chained step is on this engine"))?;
        let waited = self
            .runner
            .wait_chained(&pass.submitted, &pass.plan, pass.lane);
        let failure = match (pass.failed, waited) {
            (Some((kind, message)), _) => Some(io::Error::new(kind, message)),
            (None, Err(error)) => Some(error),
            // a handoff whose wait failed left its record: the picks it read are no answer
            (None, Ok(_)) => self.tensor_flag_refusal(),
        };
        if let Some(error) = failure {
            for behind in &mut self.program.bielik_mut()?.chained {
                behind.failed = Some((error.kind(), error.to_string()));
            }
            return Err(error);
        }
        self.program.weights_mut().tiers_mut().completed();
        let vocabulary = pass.vocabulary;
        let width = u32::try_from(vocabulary)
            .map_err(|_| io::Error::other("a vocabulary past what a pick can name"))?;
        let part = self.program.bielik_mut()?;
        part.working.selection.set_page(pass.lane)?;
        let read = pass
            .draws
            .iter()
            .enumerate()
            .map(|(stream, draw)| {
                let token = part.working.selection.token(
                    stream,
                    ScannedRow::new(&part.logits, stream * vocabulary * 4, vocabulary),
                )?;
                let selection = &part.working.selection;
                selection.chained_pick(stream, draw.is_some(), width, token as usize)
            })
            .collect::<io::Result<Vec<_>>>();
        part.working.selection.set_page(0)?;
        Ok(ChainedAnswer {
            records: read?,
            elapsed: pass.submitted.elapsed(),
        })
    }
}
