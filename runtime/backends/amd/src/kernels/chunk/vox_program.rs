// =============================================================================
// File: vox_program.rs
// Description: VoxCPM2 as a program of AMD's dense engine (ADR-0071, group 51): its constructor cuts the engine's one pool over both LMs' 36 key/value layers (half precision, 8 KiB blocks of 16 positions), places its weights arena whole on the card, keeps the planes the shared load reads on the host while they land (`VoxCapture`), and makes the program (`VoxCard`) at the seal over the shared served load (`tenta_voxcpm2::served::VoxResident`).
// Example: let engine = NativePrefillEngine::with_voxcpm2(metadata, extent, WeightsOnCard::Fit, 0, Some(card), budget)?;
// =============================================================================

use super::*;
use crate::kernels::voxcpm2::{PoolView, SeatRows, VoxCapture, VoxCard, VoxPatch, VoxRow, VoxSeat};
use tenta_device::plugin::repr::SpeechPatchesInfoRepr;
use tenta_execution_artifact::ResidentMetadata;
use tenta_voxcpm2::served::{VoxRequest, VoxResident};

/// **VoxCPM2's part of a dense engine** ([`ProgramPart::Vox`]): its weights arena, its resident metadata, the planes the
/// shared load reads on the host (kept while the weights land, dropped once the program is made) and the program.
pub(crate) struct VoxPart {
    pub(super) weights: WeightArena,
    pub(super) metadata: ResidentMetadata,
    /// The weights span's first plane: the arena's address of offset zero is that plane's address less it.
    first: u64,
    capture: Option<VoxCapture>,
    card: Option<VoxCard>,
    info: Option<SpeechPatchesInfoRepr>,
    /// Both LMs' layers: the pool's rows, base LM first.
    layers: usize,
    vocabulary: usize,
}

/// **A VoxCPM2 pool block's bytes**: sixteen positions of one key (or value) row, two heads of 128 halves; the `VOX`
/// attention's records and the step's `ROPE_KV` write read a block at this stride.
const VOX_POOL_BLOCK_BYTES: u64 = (KV_BLOCK_POSITIONS * crate::kernels::voxcpm2::KV_ROW * 2) as u64;

/// **The refusal of a VoxCPM2 arena the card does not hold whole** (ADR-0071 on AMD: card-resident only).
pub(crate) const VOX_OFF_CARD_REFUSED: &str =
    "AMD's VoxCPM2 holds its weights whole on the card: no host piece and no streamed layer";

/// **A road of the dense engine VoxCPM2's program does not run**, refused by name.
pub(crate) const VOX_ROAD_NOT_WRITTEN: &str = "this road of the dense engine runs a text program: a VoxCPM2 model speaks through group 51 alone";

/// **A text road of the dense engine asked of VoxCPM2's program**, as the engine-level error: it crosses as `INVALID`
/// (the refusal a post-norm encoder's road answers), never as a lost device.
pub(crate) fn vox_road_not_written() -> io::Error {
    crate::kernels::whisper::AmdWhisperRefusal::Unsupported(VOX_ROAD_NOT_WRITTEN.to_owned())
        .into_io()
}

impl VoxPart {
    pub(super) const fn layers(&self) -> usize {
        self.layers
    }

    pub(super) const fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    pub(super) const fn resident(&self) -> bool {
        self.card.is_some()
    }
}

/// The program's part, or the refusal of an engine that runs another.
fn vox(program: &ProgramPart) -> io::Result<&VoxPart> {
    match program {
        ProgramPart::Vox(part) => Ok(part),
        _ => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "this dense engine runs no VoxCPM2 program",
        )),
    }
}

/// [`vox`], to write.
fn vox_mut(program: &mut ProgramPart) -> io::Result<&mut VoxPart> {
    match program {
        ProgramPart::Vox(part) => Ok(part),
        _ => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "this dense engine runs no VoxCPM2 program",
        )),
    }
}

/// The made program of `part`, or the refusal of one not made yet.
fn made(part: &mut VoxPart) -> io::Result<&mut VoxCard> {
    part.card.as_mut().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "VoxCPM2's program is not made yet: its weights are written first",
        )
    })
}

impl NativePrefillEngine {
    /// **A dense engine running VoxCPM2** (profile kind 17, schedule class 6): one card; the engine's one pool cut over
    /// both LMs' key/value layers (a row of two heads of 128, half precision, [`cut_dense_pool`]) under the one byte
    /// budget where `budget` names it; the weights arena placed whole on the card ([`VOX_OFF_CARD_REFUSED`]).
    ///
    /// # Errors
    ///
    /// Metadata that is not a VoxCPM2 image, a card that cannot be opened, weights the card does not hold whole, or the
    /// pool's refusal.
    pub(crate) fn with_voxcpm2(
        metadata: ResidentMetadata,
        extent: CacheExtent,
        weights_on_card: WeightsOnCard,
        kv_in_host: u64,
        card: Option<crate::submit::NativeContext>,
        budget: Option<DenseBudget>,
    ) -> io::Result<Self> {
        let refused = |text: String| io::Error::new(io::ErrorKind::InvalidInput, text);
        let block = metadata
            .vox
            .as_ref()
            .ok_or_else(|| refused("a VoxCPM2 load carries no VoxCPM2 block".to_owned()))?;
        let shape = tenta_voxcpm2::shape::VoxShape::of_metadata(block)
            .map_err(|error| refused(error.to_string()))?;
        let layers = shape.base_lm.layers + shape.residual_lm.layers;
        let vocabulary = shape.vocab;
        // (the weights span's records: the arena runs from offset zero to the last one's end)
        let records = metadata
            .sources
            .iter()
            .filter(|source| source.destination_span == 0);
        let first = records
            .clone()
            .map(|source| source.destination_offset)
            .min()
            .ok_or_else(|| refused("a VoxCPM2 load whose weights span is empty".to_owned()))?;
        let arena_bytes = records
            .map(|source| source.destination_offset + source.destination_length)
            .max()
            .unwrap_or(0);
        let capture = VoxCapture::of(&metadata)?;
        let CacheExtent {
            regions: sequences,
            positions,
            pool,
        } = extent;
        let runner = match card {
            Some(card) => crate::kernels::qwen::DispatchRunner::open_unprobed_on(card)?,
            None => crate::kernels::qwen::DispatchRunner::open_unprobed()?,
        };
        let context = runner.context();
        let started_with = budget_baseline(context, pool)?;
        let streams = crate::kernels::catalogue::CacheStreams::HALF;
        let geometry = dense_geometry_of(sequences, positions, crate::kernels::voxcpm2::KV_ROW)?;
        let weights = place_dense_weights(DenseWeightsAsk {
            context,
            streaming: None,
            window: None,
            bytes: arena_bytes,
            on_card: weights_on_card,
            started_with,
            pool,
            geometry,
            cache_layers: layers,
            streams,
        })?;
        let held = weights.tiers().card_bytes();
        if held < arena_bytes || weights.tiers().first_streamed_layer().is_some() {
            return Err(io::Error::other(format!(
                "{VOX_OFF_CARD_REFUSED} (the card holds {held} of {arena_bytes} bytes)"
            )));
        }
        let DensePoolCut {
            fitted_from,
            fitted_to,
            block_table,
            key_cache,
            value_cache,
            pool_ledger,
            kv_extents,
            map,
            transfer,
            kv_stage,
            account_cap,
        } = cut_dense_pool(DensePoolAsk {
            context,
            geometry,
            pool,
            started_with,
            cache_layers: layers,
            kv_in_host,
            streams,
            budget,
            whole_on_one_card: true,
            rank_of_a_group: false,
            weights_stream: false,
            sequences,
            stage_sets: None,
            block_offset: BlockOffset::Bits32,
        })?;
        let seat_pool = tenta_pool_runtime::SeatPool::cut(
            tenta_cache::kv_table::KvTable::Whole(map),
            kv_extents,
            sequences,
            account_cap,
            &crate::kernels::schedule::arena_geometry(&key_cache, &value_cache, kv_extents),
        );
        let mut engine = Self {
            program: ProgramPart::Vox(Box::new(VoxPart {
                weights,
                metadata,
                first,
                capture: Some(capture),
                card: None,
                info: None,
                layers,
                vocabulary,
            })),
            stage: None,
            tensor: None,
            sharded: false,
            pipeline: None,
            pass_mode: None,
            // (the Bielik plan's figures: VoxCPM2's program reads none of them)
            rms_epsilon_bits: 0,
            suppressed: None,
            feed_forward: 0,
            query_heads: 0,
            heads: DenseHeads::WHOLE,
            streams: 0,
            opened_with: context.opened_with(),
            weight_bytes: arena_bytes,
            tiled_table: None,
            block_table,
            pool: seat_pool,
            fitted_from,
            pool_asked: pool,
            fitted_to,
            key_cache,
            cache: streams,
            value_cache,
            tokens: 0,
            dispatch_count: 0,
            omission: StageOmission::default(),
            lone_decode_row: false,
            packed_runs: Vec::new(),
            rehearse_next: false,
            parked: Vec::new(),
            transfer,
            kv_stage,
            importing: None,
            moving_seats: Vec::new(),
            parked_limit: 0,
            runner,
            geometry,
            sequences,
            active_sequence: Seat::admitted(0),
            pool_ledger,
        };
        engine.back_the_whole_pool()?;
        Ok(engine)
    }

    /// **Keeps the planes the shared load reads on the host** as a weights write lands (`VoxCapture::keep`).
    pub(super) fn vox_keep(&mut self, offset: u64, bytes: &[u8]) {
        if let ProgramPart::Vox(part) = &mut self.program
            && let Some(capture) = part.capture.as_mut()
        {
            capture.keep(offset, bytes);
        }
    }

    /// **Makes VoxCPM2's program resident** once its weights are written: the shared served load over the planes the
    /// host kept, the program placed over the arena where the load wrote it, `delta_time_mlp(sin(0))` computed once,
    /// and the model's facts answered with a seat's record bytes as `stream_state_bytes`.
    ///
    /// # Errors
    ///
    /// An engine running another program, a program made already, the shared load's refusal (a plane absent or of
    /// another shape, heads other than 128, an embedding of another form) or the program's.
    pub(crate) fn make_vox_resident(&mut self) -> io::Result<()> {
        let context = self.runner.context().clone();
        let sequences = self.sequences;
        let ledger = self.pool_ledger.clone();
        let Self {
            program, runner, ..
        } = self;
        let part = vox_mut(program)?;
        if part.card.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "VoxCPM2's program is resident already",
            ));
        }
        let capture = part.capture.take().ok_or_else(|| {
            io::Error::other("VoxCPM2's planes were not kept while the weights landed")
        })?;
        let resident = VoxResident::of_resident(
            &part.metadata,
            &capture,
            tenta_voxcpm2::served::Q4K_PRODUCTS,
        )
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error.to_string()))?;
        let weights_base = part
            .weights
            .region(part.first)?
            .checked_sub(part.first)
            .ok_or_else(|| io::Error::other("the arena's first plane lies below its base"))?;
        let mut card = VoxCard::new(
            &context,
            &resident,
            weights_base,
            &capture,
            sequences,
            ledger,
        )?;
        card.compute_time_delta(&mut |plan| runner.submit(plan).map(|_| ()))?;
        let info = resident
            .shape
            .speech_info(crate::kernels::voxcpm2::MOST_PROMPT, card.record_bytes())
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error.to_string()))?;
        part.info = Some(info);
        part.card = Some(card);
        Ok(())
    }

    /// **The resident VoxCPM2's facts** (`get_speech_patches`), `None` for an engine running another program or one not
    /// made yet.
    #[must_use]
    pub(crate) fn vox_info(&self) -> Option<SpeechPatchesInfoRepr> {
        vox(&self.program).ok().and_then(|part| part.info)
    }

    /// **The bytes one block of the pool holds** across both LMs' layers, keys and values: what a promise short by a block
    /// asks of the one budget.
    #[must_use]
    pub(crate) fn vox_block_bytes(&self) -> u64 {
        (self.key_cache.len() + self.value_cache.len()) as u64 * VOX_POOL_BLOCK_BYTES
    }

    /// **Where `seat`'s request stands**, `None` for a seat that holds none.
    #[must_use]
    pub(crate) fn vox_seat(&self, seat: usize) -> Option<&VoxSeat> {
        vox(&self.program)
            .ok()
            .and_then(|part| part.card.as_ref())
            .and_then(|card| card.seats.get(seat))
            .and_then(Option::as_ref)
    }

    /// **Whether `seat` may take `request`**, nothing moved (the row's own `INVALID` otherwise).
    ///
    /// # Errors
    ///
    /// The row's refusal.
    pub(crate) fn vox_admit_prompt(&mut self, seat: usize, request: &VoxRequest) -> io::Result<()> {
        made(vox_mut(&mut self.program)?)?.admit_prompt(seat, request)
    }

    /// **Takes `seat`'s stream state record** where it holds none (a seat lent again without its acquire takes one as an
    /// acquire would): `Ok(true)` where one was mapped. The pages are zeroed by the prompt pass.
    ///
    /// # Errors
    ///
    /// The one budget's refusal (`ResourceBusy` or `OutOfMemory`: the pool's shortage), or the driver's.
    pub(crate) fn vox_take_record(&mut self, seat: usize) -> io::Result<bool> {
        let context = self.runner.context().clone();
        let card = made(vox_mut(&mut self.program)?)?;
        if card.records.is_mapped(seat) {
            return Ok(false);
        }
        card.records.map(&context, seat)
    }

    /// **The bytes the next record take asks of the one budget**.
    #[must_use]
    pub(crate) fn vox_record_bytes(&self) -> u64 {
        vox(&self.program)
            .ok()
            .and_then(|part| part.card.as_ref())
            .map_or(0, VoxCard::record_bytes)
    }

    /// **Gives `seat`'s request and record back** (a release): nothing of its prompt stands.
    ///
    /// # Errors
    ///
    /// The driver's refusal to unmap.
    pub(crate) fn vox_release(&mut self, seat: usize) -> io::Result<()> {
        let context = self.runner.context().clone();
        let Ok(part) = vox_mut(&mut self.program) else {
            return Ok(());
        };
        let Some(card) = part.card.as_mut() else {
            return Ok(());
        };
        if let Some(held) = card.seats.get_mut(seat) {
            *held = None;
        }
        if card.records.is_mapped(seat) {
            card.records.unmap(&context, seat)?;
        }
        Ok(())
    }

    /// The pool's addresses the program's attention and writes read: both LMs' layers' arenas and the block table.
    fn vox_pool_view(&self) -> PoolView {
        PoolView {
            keys: self.key_cache.iter().map(CacheArena::va).collect(),
            values: self.value_cache.iter().map(CacheArena::va).collect(),
            table: self.block_table.va(),
        }
    }

    /// **Maps `seat`'s blocks through position `positions`** and answers its table row.
    fn vox_rows(&mut self, seat: usize, positions: usize) -> io::Result<SeatRows> {
        let row = self.row_for(Seat::admitted(seat), Claim::stage(0, positions))?;
        let table = self.block_table.va();
        let word = row
            .0
            .checked_sub(table)
            .map(|bytes| bytes / 4)
            .and_then(|word| u32::try_from(word).ok())
            .ok_or_else(|| io::Error::other("a table row outside the block table"))?;
        Ok(SeatRows {
            seat,
            table_row: row.0,
            table_word: word,
        })
    }

    /// The geometry's block, checked against the program's own stride.
    fn vox_block_holds(&self) -> io::Result<()> {
        let block = (self.geometry.block_positions() * self.geometry.row_elements() * 2) as u64;
        if self.cache != crate::kernels::catalogue::CacheStreams::HALF
            || block != VOX_POOL_BLOCK_BYTES
        {
            return Err(io::Error::other(
                "a VoxCPM2 pool whose block is not sixteen positions of two half heads of 128",
            ));
        }
        Ok(())
    }

    /// **`prefill_speech`'s rows on the card**: each seat's prompt mapped into its blocks, then the prompts in passes the
    /// scratch holds, each seat's record zeroed and written from its own rows. The seats are promised and their records
    /// taken by the caller.
    ///
    /// # Errors
    ///
    /// A mapping the pool refuses (before any pass), or the runner's refusal.
    pub(crate) fn vox_prefill(&mut self, rows: &[(usize, &VoxRequest)]) -> io::Result<()> {
        self.vox_block_holds()?;
        let mut mapped = Vec::with_capacity(rows.len());
        for &(seat, request) in rows {
            mapped.push((
                self.vox_rows(seat, request.prompt.positions.len())?,
                request,
            ));
        }
        let pool = self.vox_pool_view();
        let Self {
            program, runner, ..
        } = self;
        made(vox_mut(program)?)?
            .prefill(&pool, &mapped, &mut |plan| runner.submit(plan).map(|_| ()))
    }

    /// **One round of `step_speech_rows`'s admitted rows**: each row's seat's next position mapped, then the round.
    ///
    /// # Errors
    ///
    /// A row the program refuses (before any pass), a mapping the pool refuses, or the runner's refusal.
    pub(crate) fn vox_round(&mut self, rows: &[VoxRow<'_>]) -> io::Result<Vec<VoxPatch>> {
        self.vox_block_holds()?;
        let mut steps = Vec::with_capacity(rows.len());
        for row in rows {
            let positions = {
                let card = made(vox_mut(&mut self.program)?)?;
                card.admit_row(row.seat, row.noise.len())?.positions
            };
            steps.push(self.vox_rows(row.seat, positions + 1)?);
        }
        let pool = self.vox_pool_view();
        let Self {
            program, runner, ..
        } = self;
        made(vox_mut(program)?)?.round(&pool, rows, &steps, &mut |plan| {
            runner.submit(plan).map(|_| ())
        })
    }

    /// **[`Self::vox_round`] a dispatch a submission** (a card test's diagnostic): every dispatch's wall time beside its
    /// program, its operation and its workgroups.
    #[cfg(test)]
    pub(crate) fn vox_round_split(
        &mut self,
        rows: &[VoxRow<'_>],
        timed: &mut Vec<(String, u32, f64)>,
        captured: &mut Vec<crate::kernels::program::Dispatch>,
    ) -> io::Result<Vec<VoxPatch>> {
        self.vox_block_holds()?;
        let mut steps = Vec::with_capacity(rows.len());
        for row in rows {
            let positions = {
                let card = made(vox_mut(&mut self.program)?)?;
                card.admit_row(row.seat, row.noise.len())?.positions
            };
            steps.push(self.vox_rows(row.seat, positions + 1)?);
        }
        let pool = self.vox_pool_view();
        let Self {
            program, runner, ..
        } = self;
        made(vox_mut(program)?)?.round(&pool, rows, &steps, &mut |plan| {
            captured.extend_from_slice(plan);
            for dispatch in plan {
                let started = std::time::Instant::now();
                runner.submit(std::slice::from_ref(dispatch))?;
                let seconds = started.elapsed().as_secs_f64();
                let name = if format!("{:?}", dispatch.program) == "VoxOps" {
                    format!(
                        "VoxOps op {}",
                        dispatch
                            .arguments
                            .first()
                            .map_or(0, |(_, word)| word & 0xffff_ffff)
                    )
                } else {
                    format!("{:?}", dispatch.program)
                };
                timed.push((name, dispatch.workgroups, seconds));
            }
            Ok(())
        })
    }

    /// **A captured plan submitted again** in runs of the round's own size (a card test's diagnostic): its wall.
    #[cfg(test)]
    pub(crate) fn vox_submit_again(
        &mut self,
        plan: &[crate::kernels::program::Dispatch],
    ) -> io::Result<(f64, f64)> {
        let started = std::time::Instant::now();
        let submitted = self.runner.submit_deferred(plan)?;
        let published = started.elapsed().as_secs_f64();
        self.runner.wait_deferred(&submitted, plan)?;
        Ok((published, started.elapsed().as_secs_f64()))
    }

    /// **`encode_reference`**: a reference's samples to latent patches, frame-major.
    ///
    /// # Errors
    ///
    /// A reference of no whole patch, or the runner's refusal.
    pub(crate) fn vox_encode_reference(&mut self, samples: &[f32]) -> io::Result<Vec<f32>> {
        let Self {
            program, runner, ..
        } = self;
        made(vox_mut(program)?)?
            .encode_reference(samples, &mut |plan| runner.submit(plan).map(|_| ()))
    }
}
