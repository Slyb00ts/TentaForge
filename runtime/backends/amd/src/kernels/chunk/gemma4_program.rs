// =============================================================================
// File: gemma4_program.rs
// Description: Gemma 4's text program as a program of AMD's dense engine (the owner's order of 2026-12-02: kind 16 is a dense model like the others, not a side engine): its constructor cuts the engine's one pool over the model's KvRows, places its weights arena with the per-layer token table first to leave the card (place_gather_part), and steps the program over the engine's seats, rows and roads.
// Example: let engine = NativePrefillEngine::with_gemma4(metadata, 256, extent, WeightsOnCard::Fit, 0, Some(card), budget)?;
// =============================================================================

use super::*;
use crate::kernels::gemma4::{
    GEMMA4_WAVE_ROWS, Gemma4Engine, Gemma4PoolView, Gemma4Run, Gemma4Share, Gemma4Weights, Picked,
    RowDraw, StepAnswers, gemma4_lanes,
};
use tenta_execution_artifact::ResidentMetadata;
use tenta_pool_runtime::KvRows;
use tenta_schedule::shared_kv::RowsRead;

/// **Gemma 4's part of a dense engine** ([`ProgramPart::Gemma4`]): its weights arena (the engine's placement, tiers and
/// reports read it as they read the Bielik plan's), its resident metadata, where its table's part lies, and the
/// program, made once the weights are written ([`NativePrefillEngine::make_gemma4_resident`]).
pub(crate) struct Gemma4Part {
    pub(super) weights: WeightArena,
    pub(super) metadata: ResidentMetadata,
    /// Where the per-layer token table's part begins and whether it lies in host memory.
    pub(super) table_part: (u64, bool),
    /// **The arena's bytes the card holds** (from its first byte): past them its host piece holds the rest.
    pub(super) on_card: u64,
    /// **The card slot a layer past the card is copied into once a pass** (slice 5's staging), held as weights; `None`
    /// where every layer is on the card or the layers past it are read in place.
    pub(super) stage: Option<crate::memory::MemoryBuffer>,
    pub(super) engine: Option<Gemma4Engine>,
    /// **The rows a batched decode answered**, in its streams' order, until the batched head's readers take them
    /// ([`NativePrefillEngine::gemma4_take_rows`]): the Bielik plan's batched step leaves its rows on the card for the
    /// head the same way.
    pub(super) pending: Vec<Vec<f32>>,
    /// **The marks of the ring passes** (`tenta_pool_runtime::RingMarks`): each chained pass's on the card, committed
    /// once the chain has drained ([`NativePrefillEngine::gemma4_complete_chained`]); each seat's chained passes since
    /// its rings last dropped; and a drop that failed after its pass's effect, which refuses every later step by name.
    pub(super) rings: tenta_pool_runtime::RingMarks,
    /// **The pool's lanes as an image names them** (ADR-0013 amendment of 2026-12-05, ring images): one a lane, its
    /// window (zero for full attention), its first layer row and its rows; empty for a pool of one lane.
    pub(super) image_lanes: Vec<(u32, u32, u32)>,
    /// **The rank of a tensor group this engine is** (ADR-0049 amendment of 2026-12-06), its arena the rank's packed
    /// window of the model's; `None` for a model whole on its card.
    pub(super) share: Option<Gemma4Share>,
    /// **Whether the model's precision names the FP8 prompt products** (ADR-0016 amendment of 2026-12-07): the program
    /// cuts them as it is made ([`Gemma4Engine::new`]).
    pub(super) fp8_prompt: bool,
    /// **Which passes' products the plan asks Muse Glimmer's per-token eight-bit activations of** (ADR-0050 amendment of
    /// 2026-12-19): the program admits them over its planes as it is made ([`Gemma4Engine::admit_muse_int8`]).
    pub(super) token_int8: crate::kernels::precision::TokenInt8,
    /// **The pass scratch record of a whole card's wide wave** (ADR-0067 amendment of 2026-12-08), opened once the
    /// program is made; `None` where its scratch holds its widest wave whole.
    pub(super) scratch: Option<super::gemma4_pass_scratch::Gemma4PassScratch>,
    /// **The cut budget of the `prefill_rows` being run** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut
    /// by its layers), set by the resident model around a lone chunk's call; `None` otherwise.
    pub(super) prompt_cut: Option<std::time::Duration>,
    /// **The seat whose prompt pass a cut left**, its run, the ring marks its pass took and the blocks its lanes held:
    /// the same run on the same blocks goes on with it; anything else on that seat gives it up.
    pub(super) cut: Option<SeatCut>,
}

/// **A seat's prompt pass a cut left** (ABI 80): the pass's run, the ring marks it took (committed at its end) and the
/// blocks each of its lanes held when it stopped (a pass goes on only over the blocks it wrote).
pub(crate) struct SeatCut {
    seat: usize,
    first: usize,
    tokens: Vec<u32>,
    read: RowsRead,
    marks: Vec<tenta_pool_runtime::LaneMark>,
    blocks: Vec<Vec<u32>>,
}

/// **How Gemma 4's programs address a pool block** (2026-12-06): its tiled attention (`attention_flash_wide`'s `far`
/// tile) and its pool write (`norm_pool`) form a block's bytes in 64 bits, so its pool reaches the table's ceiling. A
/// lane block of the 12B is 64 KiB and of the 31B 128 KiB, so a 32-bit offset wraps at 65,536 and 32,768 blocks: the
/// 12B's rings read another seat's keys past it. `the_programs_address_a_pool_as_gemma4_block_offset_says` holds this
/// word to the programs' own code.
pub(crate) const GEMMA4_BLOCK_OFFSET: BlockOffset = BlockOffset::Bits64;

/// The refusal of Muse Glimmer's exact products where a card's share of a plane is not whole pairs of `Q4_K` blocks.
pub(crate) const MUSE_EXACT_UNRUN_REFUSED: &str = "Muse Glimmer's exact products on this group: a rank's share of a \
     plane is an odd count of Q4_K blocks, which the exact step product does not run; its eight-bit products \
     (`--prompt-precision` and `--decode-precision` left at the default) serve it";

impl Gemma4Part {
    /// The model's layer count, from its metadata.
    pub(super) fn layers(&self) -> usize {
        self.metadata
            .gemma4
            .as_ref()
            .map_or(0, |block| block.layers.len())
    }

    /// The model's vocabulary, from its metadata.
    pub(super) fn vocabulary(&self) -> usize {
        self.metadata
            .gemma4
            .as_ref()
            .map_or(0, |block| block.vocabulary as usize)
    }
}

/// **The refusal of a Gemma 4 arena whose weights the card does not hold** (the coordinator's decision of 2026-12-02:
/// card-resident first): only the per-layer token table may leave the card, whole, by `place_gather_part`'s rule.
///
/// **The interleaved planes rest on it** (b1 of the one-client decode plan, 2026-12-06): the engine lays its `Q4_0`
/// planes out in the interleaved layout in place on the card, once, as it is made (`gemma4::interleave_planes`). A
/// road that wrote a plane's bytes after that (weights streamed into a slot, a stage of a span, a rank's share) would
/// write the file's row-major rows where the products read interleaved ones, so a road of that kind lays its planes out
/// the same way before it lifts this refusal; `load_weights` refuses a write into the arena once the program is made.
/// **The refusal of a Gemma 4 rank whose window the card does not hold whole**: a rank of a tensor group reads every
/// plane of its share on its card, the per-layer token table included (the program reads no table in host memory on a
/// rank, `Gemma4Engine::new`).
pub(crate) const GEMMA4_RANK_OFF_CARD_REFUSED: &str = "a Gemma 4 rank of a tensor group holds its window whole on its card, the per-layer token table included";

pub(crate) const GEMMA4_STREAMED_WEIGHTS_REFUSED: &str = "a Gemma 4 model's weights streamed from a disk tier are \
     not served yet (ADR-0016 amendment of 2026-12-02, slice 5): the card holds the arena, and host memory whatever \
     part of it the card cannot";

/// **A Gemma 4 FP8 cache over key norms past its fixed scale** (ADR-0050 amendment of 2026-12-07).
pub(crate) const GEMMA4_FP8_KEY_BOUND_REFUSED: &str = "a Gemma 4 FP8 cache whose keys, head-normed by the file's \
     weights and stored at a fixed scale of 16, can pass E4M3's 448: serve it with --kv-cache f16";

impl NativePrefillEngine {
    /// **A dense engine running Gemma 4's text program** (profile kind 16): one card, or a rank of a tensor group
    /// where `share` names it (never a stage of a span); the engine's one pool cut over the model's `KvRows` (a rank's
    /// over its own shape's, `gemma4_rank_shape`, its arena the rank's packed window held whole on its card
    /// ([`GEMMA4_RANK_OFF_CARD_REFUSED`]), its pool backed whole at the cut as every rank's is) (a key and a value arena a row, half precision,
    /// [`cut_dense_pool`]), under the one byte budget where `budget` names it; the weights arena placed whole on the
    /// card, or with its per-layer token table's part alone in host memory where the card cannot hold it
    /// (`place_gather_part`), or, where the card cannot hold even the arena before the table, with the fit's tail in
    /// host memory (the split arena's host piece, the same address range as its card piece, so every plane is read at
    /// the address it has on a whole card, over the bus where it lies in host memory); a layer streamed from a disk
    /// tier is refused by name ([`GEMMA4_STREAMED_WEIGHTS_REFUSED`]).
    ///
    /// # Errors
    ///
    /// Metadata that is not a Gemma 4 image, a card that cannot be opened, a weights placement that streams from
    /// disk, a rank whose window is not whole on its card, or the pool's refusal.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_gemma4(
        metadata: ResidentMetadata,
        word_rows: usize,
        extent: CacheExtent,
        weights_on_card: WeightsOnCard,
        kv_in_host: u64,
        card: Option<crate::submit::NativeContext>,
        budget: Option<DenseBudget>,
        share: Option<Gemma4Share>,
        fp8_prompt: bool,
        token_int8: crate::kernels::precision::TokenInt8,
        cache: crate::kernels::catalogue::CacheStreams,
    ) -> io::Result<Self> {
        // **the FP8 cache is the 31B's alone, on one card or a rank of its pair** (ADR-0050 amendment of 2026-12-07;
        // ADR-0049 amendment of 2026-12-07, the group's FP8 cache): its rows are plain codes (`CacheStreams::GEMMA4_FP8`),
        // read by the FP8 programs of its layers' attention, which the program's admission asks of the shape it cuts
        // (a rank's its own)
        let streams = if cache == crate::kernels::catalogue::CacheStreams::HALF {
            cache
        } else if cache.fp8_keys {
            crate::kernels::catalogue::CacheStreams::GEMMA4_FP8
        } else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "a Gemma 4 pool holds half precision or the FP8 cache",
            ));
        };
        let CacheExtent {
            regions: sequences,
            positions,
            pool,
        } = extent;
        // (a rank's rows are its pool shape's: its own shape's, a sliced group's the model's, `gemma4_pool_shape`)
        let shape = match &share {
            Some(share) => {
                crate::kernels::gemma4::gemma4_pool_shape(&metadata.shape, share.rank, share.ranks)?
            }
            None => metadata.shape,
        };
        let rows = KvRows::of(&shape).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "the Gemma 4 shape states no key/value rows",
            )
        })?;
        // **a sliced group's table holds `16 · s` positions a block** (ADR-0049 amendment of 2026-12-12, decision 6):
        // this card its sixteen rows of each, so its geometry's block is the table's, a position of it `1/s` of a row
        // (a block's bytes sixteen rows), and its lanes, rings and table count positions in the table's blocks
        let table_block = share.as_ref().map_or(KV_BLOCK_POSITIONS, |share| {
            crate::kernels::gemma4::gemma4_table_block(&metadata.shape, share.ranks)
        });
        let [_, part] =
            tenta_execution_artifact::gemma4_weight_parts(&metadata).map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("the Gemma 4 weights parts: {error}"),
                )
            })?;
        // (a rank's arena is its packed window of the model's)
        let arena_bytes = share
            .as_ref()
            .map_or(part.offset + part.length, |share| share.window.bytes());
        let runner = match card {
            Some(card) => crate::kernels::qwen::DispatchRunner::open_unprobed_on(card)?,
            None => crate::kernels::qwen::DispatchRunner::open_unprobed()?,
        };
        let context = runner.context();
        let started_with = budget_baseline(context, pool)?;
        // **the pool's lanes** (ADR-0069 amendment of 2026-12-05): a seat of `L` lanes is `L` regions of the table, an
        // arena a lane's slot; one lane of every row while the rings are off, the pool before the lanes
        let lanes = gemma4_lanes(&rows);
        // **`W` is the host's prompt word** (decision 4, the policy's chunk, the one composition the host's figures read):
        // a ring cut for it holds a word of one seat whole
        let word_rows =
            tenta_pool_runtime::ring_word_rows(lanes.lanes().len(), word_rows, GEMMA4_WAVE_ROWS)?;
        let image_lanes = tenta_pool_runtime::image_lanes_of(&lanes)?;
        let regions = sequences
            .checked_mul(lanes.lanes().len())
            .ok_or_else(|| io::Error::other("a Gemma 4 pool's regions past the address space"))?;
        // (a pool of ring lanes cuts its host store and its disk tier as one lane does: the shared roads read a seat by
        // its lanes, `SeatLanes::lane_regions`, the table stages a seat's full lanes together and a staged pass reads
        // them through one window, `kv_stage::staged_rows_of`)
        // **each kind by its own rule** (ADR-0049 amendment of 2026-12-12 for a pair whose kinds split differently): a
        // lane whose layers are cut by key heads in a sliced group's table holds every position of a block, `s` tiles of
        // sixteen rows of `1/s` of the row, read through the tiled table; a sliced lane its sixteen rows.
        let tiles = table_block / KV_BLOCK_POSITIONS;
        let tiled_lanes = match share.as_ref().filter(|_| tiles > 1) {
            Some(share) => crate::kernels::gemma4::gemma4_tiled_lanes(
                &crate::kernels::gemma4::gemma4_rank_places(
                    &metadata.shape,
                    share.rank,
                    share.ranks,
                )?,
                &rows,
                &lanes,
            )?,
            None => Vec::new(),
        };
        let geometry = if table_block == KV_BLOCK_POSITIONS {
            dense_geometry_of(regions, positions, rows.row_elements())?
        } else {
            crate::kernels::chunk::gemma4_sliced_geometry(
                regions,
                positions,
                rows.row_elements(),
                table_block,
            )?
        };
        let most = geometry
            .whole_blocks()
            .map_err(io::Error::other)?
            .min(GEMMA4_BLOCK_OFFSET.addressable_blocks(&[]))
            .saturating_mul(KV_BLOCK_POSITIONS);
        let asked = pool;
        let pool = tenta_pool_runtime::lane_pool(pool, lanes.lanes().len(), most)?;
        // **a cap is said** (the review of the ring switch's fixes): the bytes past the table's reach serve no claim
        if let (KvPoolSize::Positions(asked), KvPoolSize::Positions(cut)) = (asked, pool)
            && asked.saturating_mul(lanes.lanes().len()) > cut
        {
            eprintln!(
                "tenta-backend-amd gemma4_lane_pool asked_positions={asked} lanes={} lane_positions={cut} \
                 capped_at_table_blocks={}",
                lanes.lanes().len(),
                cut / KV_BLOCK_POSITIONS
            );
        }
        // (the host prices a pool's position at a whole row, `lane_pool`'s rule, and a sliced group's card holds `1/s` of a
        // row a position: so the pool asked, and the table's reach above, are counted in a card's rows, sixteen a table
        // block, the dense cut's own count of a block of this geometry; a pool of `16 · s`-position blocks holds `s` times
        // the positions the host priced)
        let place = |on_card: WeightsOnCard| {
            place_dense_weights(DenseWeightsAsk {
                context,
                streaming: None,
                window: share.as_ref().map(|share| share.window.clone()),
                bytes: arena_bytes,
                on_card,
                started_with,
                pool,
                geometry,
                cache_layers: lanes.width(),
                streams,
            })
        };
        // **the table is the first to leave the card, and whole** (decision 5): the fit's own answer, and where it
        // could not hold the arena, the arena placed again with the card holding at most its head before the table;
        // **and where the card cannot hold even that, the fit's tail is in host memory** (slice 5's host tier): the
        // split arena's card and host pieces are one address range, so the program reads every plane where a whole
        // card's reads it, a plane past the card over the bus, and the bits are a whole card's
        let mut weights = place(weights_on_card)?;
        let on_card = weights.tiers().card_bytes();
        let mut table_in_host = false;
        if share.is_some() && on_card < arena_bytes {
            return Err(io::Error::other(format!(
                "{GEMMA4_RANK_OFF_CARD_REFUSED} (the card holds {on_card} of its {arena_bytes} bytes)"
            )));
        }
        const _: () = assert!(tenta_spill::CARD_SLOTS == 2);
        const _: () = assert!(crate::memory::PAGE_BYTES == tenta_placement::SPILL_PAGE);
        let mut slots = 0;
        if on_card < arena_bytes {
            let slot = if !fp8_prompt && on_card < part.offset {
                tenta_execution_artifact::layered_slot_bytes(&metadata, crate::memory::PAGE_BYTES)
                    .map_err(|error| io::Error::other(error.to_string()))?
            } else {
                0
            };
            let (gather, stage_bytes) = tenta_placement::GatherPart {
                start: part.offset,
                row_bytes: part.row_bytes,
            }
            .layered_parts(
                arena_bytes,
                on_card,
                crate::kernels::working::CHUNK_TOKENS as u64,
                slot,
            )
            .ok_or_else(|| io::Error::other("invalid layered weight placement"))?;
            slots = stage_bytes;
            if let Some(gather) = gather {
                drop(weights);
                weights = place(WeightsOnCard::AtMost(gather.card))?;
                table_in_host = true;
            }
        }
        let held = weights.tiers().card_bytes();
        if weights.tiers().first_streamed_layer().is_some() {
            return Err(io::Error::other(format!(
                "{GEMMA4_STREAMED_WEIGHTS_REFUSED} (the card holds {held} of {arena_bytes} bytes, {} stream)",
                weights.tiers().spill_bytes()
            )));
        }
        // (any card part is a placement the program reads: past it, the layers before the table lie in the host piece
        // of the same range, the table where the gather part put it)
        // **a layer past the card is copied through two card slots once a pass** (slice 5's staging, the coordinator's
        // orders of 2026-12-12 and 2026-12-13, the double buffer): each slot the widest layer's span, the two taken from the
        // card's part of the weights, so the card holds what the plan gave the
        // weights and the pool beside them is what it was; the FP8 prompt reads such a layer in place (its references are
        // keyed by a plane's arena address)
        let mut stage = None;
        let mut held = held;
        if slots != 0 {
            drop(weights);
            let resident = held
                .checked_sub(slots)
                .ok_or_else(|| io::Error::other("stage exceeds the placed weights"))?;
            weights = place(WeightsOnCard::AtMost(resident))?;
            held = weights.tiers().card_bytes();
            stage = Some(
                crate::memory::MemoryBuffer::allocate(
                    context,
                    slots,
                    crate::memory::MemoryKind::DeviceData,
                )?
                .held_as(crate::memory::ChargedAs::Weights),
            );
        }
        if held < part.offset.min(arena_bytes) {
            eprintln!(
                "tenta-backend-amd gemma4_weights_in_host bytes={} card={held} arena={arena_bytes} read_over={}",
                arena_bytes - held,
                if stage.is_some() { "staged" } else { "bus" }
            );
        }
        // (a staged pass reads a row its layers share apart once a reading, each into the set the row's window names:
        // `KvRows::stage_sets`; asked only where a disk tier is)
        let stage_sets = match budget
            .as_ref()
            .and_then(|budget| budget.disk_store.as_ref())
        {
            Some(_) => Some(rows.stage_sets(&lanes).ok_or_else(|| {
                io::Error::other("a Gemma 4 pool whose rows no staged pass can read over two sets")
            })?),
            None => None,
        };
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
            mut kv_stage,
            account_cap,
        } = cut_dense_pool(DensePoolAsk {
            context,
            geometry,
            pool,
            started_with,
            cache_layers: lanes.width(),
            kv_in_host,
            streams,
            budget,
            whole_on_one_card: share.is_none(),
            rank_of_a_group: share.is_some(),
            weights_stream: false,
            sequences: regions,
            stage_sets,
            block_offset: GEMMA4_BLOCK_OFFSET,
        })?;
        // (the tiled table mirrors the table as it was cut)
        let table_raw = map.to_le_bytes();
        // (a staged seat's rows: one a full lane, the lanes staged together)
        if let Some(stage) = kv_stage.as_mut() {
            let full = lanes
                .lanes()
                .iter()
                .filter(|lane| lane.window.is_none())
                .count();
            stage.hold_rows(context, full)?;
        }
        let mut seat_pool = tenta_pool_runtime::SeatPool::cut(
            tenta_cache::kv_table::KvTable::Whole(map),
            kv_extents,
            regions,
            account_cap,
            &crate::kernels::schedule::arena_geometry(&key_cache, &value_cache, kv_extents),
        );
        let mut seat_lanes =
            tenta_pool_runtime::SeatLanes::of(&lanes, table_block, sequences, word_rows)
                .ok_or_else(|| io::Error::other("a Gemma 4 pool's lanes"))?;
        // **a lone prompt's wide waves** (2026-12-08): a whole card's or a pair's rank's wide prompt (every road its
        // products take, 2026-12-16; never a group cut in sequence slices) runs two of the host's words in one pass, its seat's rings promised for them only for that run (`SeatLanes::word_of_run`)
        let ranks = share.as_ref().map_or(1, |share| share.ranks);
        let wide_prompt = crate::kernels::gemma4::gemma4_wide_prompt(&metadata.shape, ranks);
        seat_lanes.widen(crate::kernels::gemma4::gemma4_wave_rows(wide_prompt, ranks));
        if let tenta_cache::kv_table::KvTable::Whole(table) = &mut seat_pool.table {
            seat_lanes.hold_rings(table).map_err(io::Error::other)?;
            // (a seat the card could hold whole is promised from it alone, a seat past it the store for its full
            // lanes: ADR-0069 amendment of 2026-12-08)
            if seat_lanes.lanes() > 1 {
                table.promise_the_store_past_the_card();
            }
        }
        seat_pool.lay_lanes(seat_lanes).map_err(io::Error::other)?;
        let sharded = share.is_some();
        let mut engine = Self {
            program: ProgramPart::Gemma4(Box::new(Gemma4Part {
                weights,
                metadata,
                table_part: (part.offset, table_in_host),
                on_card: held,
                stage,
                engine: None,
                pending: Vec::new(),
                rings: tenta_pool_runtime::RingMarks::new(sequences),
                image_lanes,
                share,
                fp8_prompt,
                token_int8,
                scratch: None,
                prompt_cut: None,
                cut: None,
            })),
            stage: None,
            tensor: None,
            sharded,
            pipeline: None,
            pass_mode: None,
            // (the Bielik plan's figures: a Gemma 4 program reads none of them)
            rms_epsilon_bits: 0,
            suppressed: None,
            feed_forward: 0,
            query_heads: 0,
            heads: DenseHeads::WHOLE,
            streams: 0,
            opened_with: context.opened_with(),
            weight_bytes: arena_bytes,
            tiled_table: if tiled_lanes.iter().any(|tiled| *tiled) {
                Some(TiledTable::of(
                    context,
                    &table_raw,
                    tiles,
                    tiled_lanes.clone(),
                )?)
            } else {
                None
            },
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
        // (a rank's pool is backed whole at the cut, as every rank's and stage's is)
        engine.back_the_whole_pool()?;
        Ok(engine)
    }

    /// **Makes Gemma 4's program resident** once its weights are written ([`Self::load_weights`]): the program reads
    /// the arena where the placement put it (the table's part in host memory where it left the card) and copies
    /// `constants` (the image's constants span) to the card.
    ///
    /// # Errors
    ///
    /// An engine running another program, weights not written, or the program's own refusal.
    pub(crate) fn make_gemma4_resident(
        &mut self,
        constants: &[u8],
        off_grid: Option<&str>,
    ) -> io::Result<()> {
        let context = self.runner.context().clone();
        let ProgramPart::Gemma4(part) = &mut self.program else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this dense engine runs no Gemma 4 program",
            ));
        };
        // **made once** over the weights the file wrote: the engine lays its planes out in place as it is made, so a
        // second making would lay out planes already laid out
        if part.engine.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "Gemma 4's program is resident already: its planes are laid out once, over the weights as written",
            ));
        }
        let (table_offset, table_in_host) = part.table_part;
        let arena_bytes = self.weight_bytes;
        // (the arena's first byte: a rank's is its window's first kept byte of the model's)
        let first = part
            .share
            .as_ref()
            .map_or(Some(0), |share| {
                share.window.ranges().next().map(|(start, _)| start)
            })
            .ok_or_else(|| io::Error::other("a Gemma 4 rank's window that holds nothing"))?;
        let card = part.weights.region(first)?;
        let stage = part
            .stage
            .as_ref()
            // (the two slots lie one behind the other: the first's address and one slot's bytes)
            .map(|slots| {
                (
                    slots.va(),
                    slots.size() as u64 / tenta_spill::CARD_SLOTS as u64,
                )
            });
        let weights = if table_in_host {
            Gemma4Weights {
                card,
                card_bytes: table_offset,
                table: Some((
                    part.weights.region(table_offset)?,
                    arena_bytes - table_offset,
                )),
                on_card: part.on_card,
                stage,
            }
        } else {
            Gemma4Weights {
                card,
                card_bytes: arena_bytes,
                table: None,
                on_card: part.on_card,
                stage,
            }
        };
        let mut engine = Gemma4Engine::new(
            &context,
            &part.metadata,
            weights,
            constants,
            self.geometry.positions(),
            part.share.as_ref(),
            part.fp8_prompt,
        )?;
        // (Muse Glimmer's eight-bit activations where the plan names them and its planes hold the trained grid)
        part.token_int8 = engine.admit_muse_int8(part.token_int8, off_grid);
        // **an exact pass needs every plane in whole pairs of `Q4_K` blocks** (the step product's unit): a pair rank's
        // share of `ffn_down` is 39 blocks, so Muse Glimmer's exact road on a pair is refused by name here, before any
        // pass, where its first prompt failed part-way; the eight-bit products (the served default) run it
        if let Some((plane, columns)) = engine.muse_exact_unrun()
            && !(part.token_int8.prompt && part.token_int8.decode)
        {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "{MUSE_EXACT_UNRUN_REFUSED} ({plane} holds {columns} columns on this card)"
                ),
            ));
        }
        // **the FP8 cache's fixed key scale holds only under the file's key norms** (ADR-0050 amendment of 2026-12-07):
        // a key stored as `16 · k` must stay inside E4M3's 448, so a fine-tune whose norms reach past it is refused
        #[allow(clippy::cast_precision_loss)]
        let bound =
            engine.key_bound() * crate::emitter::gemma4_program::GEMMA4_FP8_KEY_SCALE as f32;
        if self.cache.fixed_key_scale
            && (bound.is_nan() || bound >= crate::emitter::gemma4_program::GEMMA4_FP8_LARGEST)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{GEMMA4_FP8_KEY_BOUND_REFUSED} (its keys reach {bound} at the cache's scale)"
                ),
            ));
        }
        // **a lone prompt's wide wave maps its rows as a record of `P`** (ADR-0067 amendment of 2026-12-08): the
        // working set holds the floor word's, and the start line says what a wide wave takes
        part.scratch = super::gemma4_pass_scratch::Gemma4PassScratch::of(&engine);
        if let Some(scratch) = &part.scratch {
            eprintln!(
                "tenta-backend-amd pass_scratch {} rows_mapped={GEMMA4_WAVE_ROWS} record=P",
                scratch.line()
            );
        }
        part.engine = Some(engine);
        Ok(())
    }

    /// **One step of Gemma 4's program over this engine's seats**: each run `(seat, tokens, first, logits)` writes
    /// `tokens` at positions `first ..` of its seat and answers the rows `logits` reads (none, its last, every one). The pass's room is made and each seat's row mapped by the
    /// engine's own roads ([`Self::ready_rows`], `row_for`: the write's word, the card's room, a staged seat's stage
    /// row) before the program reads the rows it names; the logits of each run that asks for them come back in order.
    ///
    /// **A staged seat** (decision 8: the one request past the card and the host store) reads its blocks on the disk
    /// tier through the stage window: its row names them as the window's slots (`staged_or`), and every wave of the
    /// step is published as a staged pass (`kv_stage::StagedReads::run`), each row of the pool a load read into its set
    /// before its first reader and handed on after its last, by the one rule of `kv_stage::stage_marks`.
    ///
    /// # Errors
    ///
    /// An engine running another program or not yet resident, a seat named twice, the pool's refusal (an ordinary
    /// `BUSY` where it is short of room), or the program's.
    pub(crate) fn gemma4_step(
        &mut self,
        runs: &[(Seat, &[u32], usize, RowsRead)],
    ) -> io::Result<Vec<Option<Vec<f32>>>> {
        self.gemma4_step_drawn(runs, &[]).map(|(rows, _)| rows)
    }

    /// **[`Self::gemma4_step`] with each row read answered as `draws` says** (`Gemma4Engine::step_drawn`): a row picked
    /// on the card answers no logits; the picks come back in the rows' order.
    fn gemma4_step_drawn(
        &mut self,
        runs: &[(Seat, &[u32], usize, RowsRead)],
        draws: &[RowDraw],
    ) -> io::Result<StepAnswers> {
        // **a cut pass goes on, or is given up** (ABI 80): the same lone run on the same blocks takes the marks its pass
        // took and the layers it left; any other step naming its seat, or a cut step of another seat, gives it up
        let budget = match &self.program {
            ProgramPart::Gemma4(part) => part.prompt_cut.filter(|_| runs.len() == 1),
            _ => None,
        };
        let held = self.gemma4_take_cut(runs, budget.is_some());
        // **a refusal before the program ran keeps the cut** (the same call goes on with it later): the program's record
        // goes back where it was taken from
        let stepped = match self.gemma4_prepare(runs) {
            Ok(stepped) => stepped,
            Err(error) => {
                self.gemma4_keep_cut(held);
                return Err(error);
            }
        };
        // **a rank's step reads no staged pass** (the program's own refusal, made before a mark is taken; the planned
        // pass is forgotten, so a later step that stages nothing is not refused by it)
        if self.tensor.is_some()
            && let Some(stage) = self.kv_stage.as_mut().filter(|stage| stage.has_pass())
        {
            stage.forget();
            self.gemma4_keep_cut(held);
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                crate::kernels::gemma4::GROUP_STAGED_REFUSED,
            ));
        }
        // **a budgeted step the program did not hand a cut to runs from the first layer**: the engine's record of a cut
        // goes on only with the program's (its marks, its seat and blocks), so one the program gave up or lost is
        // dropped here, never continued over rows no step of this call wrote
        let continues = held.is_some();
        // **the pass's marks, taken before it runs** (decision 3: a mark is its request's; one the pass does not commit
        // is dropped with it)
        let marks = match held.map(|cut| cut.marks) {
            Some(marks) => marks,
            None => tenta_pool_runtime::RingMarks::take(
                &mut self.pool.lanes,
                runs.iter().map(|&(seat, tokens, first, read)| {
                    (
                        seat.index(),
                        tenta_pool_runtime::next_pass_first(
                            first,
                            tokens.len(),
                            matches!(read, RowsRead::Every),
                        ),
                    )
                }),
            ),
        };
        let view = self.gemma4_view();
        // the staged seat's blocks on the tier, where its row was written through the window: the step's waves read them
        let mut staged = match self
            .kv_stage
            .as_mut()
            .and_then(crate::kernels::schedule::kv_stage::KvStage::take_pass)
        {
            Some(tier) => {
                let reads = self.transfer.stage_reads(self.key_cache.len())?;
                let stage = self
                    .kv_stage
                    .as_mut()
                    .ok_or_else(|| io::Error::other("a staged pass with no stage"))?;
                Some(crate::kernels::schedule::kv_stage::StagedReads {
                    stage,
                    reads,
                    runs: tier,
                })
            }
            None => None,
        };
        let ProgramPart::Gemma4(part) = &mut self.program else {
            return Err(io::Error::other("the Gemma 4 program left this engine"));
        };
        let engine = part
            .engine
            .as_mut()
            .ok_or_else(|| io::Error::other("the Gemma 4 program left this engine"))?;
        // **a rank's step is its group's** (ADR-0049 amendment of 2026-12-06): the card's group state is lent to the
        // program for the step, each wave asking it for its frame, and taken back whatever the step answered
        engine.group = self.tensor.take();
        // the drafter's append reads each run's seat (ADR-0016 amendment of 2026-12-07)
        engine.name_run_seats(runs.iter().map(|(seat, ..)| seat.index()).collect());
        if budget.is_some() && !continues {
            engine.drop_cut();
        }
        engine.prompt_cut = budget;
        let answered = engine.step_drawn(&view, &stepped, staged.as_mut(), draws);
        engine.prompt_cut = None;
        self.tensor = engine.group.take();
        // **a pass cut at a layer's end committed nothing** (ABI 80): its seat stands where it stood, its marks wait with
        // the cut for the pass's end
        if let Err(error) = &answered
            && crate::kernels::gemma4::is_prompt_pass_cut(error)
            && let [(seat, tokens, first, read)] = runs
        {
            let blocks = self.gemma4_seat_blocks(seat.index());
            if let ProgramPart::Gemma4(part) = &mut self.program {
                part.cut = Some(SeatCut {
                    seat: seat.index(),
                    first: *first,
                    tokens: tokens.to_vec(),
                    read: *read,
                    marks,
                    blocks,
                });
            }
            return Err(crate::kernels::gemma4::prompt_pass_cut());
        }
        let answered = answered?;
        // the pass ran: a rise of its seats is owed no more step
        let seats: Vec<usize> = runs
            .iter()
            .flat_map(|(seat, ..)| self.lane_regions(seat.index()))
            .collect();
        self.pool.note_stepped(&seats);
        // **the pass committed: its seats' rings drop below what it read** (decision 3): the program refuses a step while
        // a chained pass is on the card (`Gemma4Engine::step_drawn`), so no pass in flight reads a row a drop moves
        self.drop_after_effect(marks);
        Ok(answered)
    }

    /// **The marks of the cut pass `runs` goes on with** (ABI 80), taken out of the cut: where a cut budget is carried
    /// (`cutting`) and `runs` is the cut's own lone run over the blocks it left. Otherwise the cut is given up where
    /// `runs` names its seat or is a cut step itself (one kept set of rows), its marks dropped with it (a mark the pass
    /// does not commit is dropped with it), and the engine runs from the first layer.
    fn gemma4_take_cut(
        &mut self,
        runs: &[(Seat, &[u32], usize, RowsRead)],
        cutting: bool,
    ) -> Option<SeatCut> {
        let ProgramPart::Gemma4(part) = &self.program else {
            return None;
        };
        let cut = part.cut.as_ref()?;
        let continues = cutting
            && matches!(runs, [(seat, tokens, first, read)]
                if seat.index() == cut.seat && *tokens == cut.tokens.as_slice() && *first == cut.first
                    && *read == cut.read);
        let names = runs.iter().any(|(seat, ..)| seat.index() == cut.seat);
        let same_blocks = continues && self.gemma4_seat_blocks(cut.seat) == cut.blocks;
        if continues && same_blocks {
            let ProgramPart::Gemma4(part) = &mut self.program else {
                return None;
            };
            return part.cut.take();
        }
        if names || cutting {
            self.gemma4_drop_cut();
        }
        None
    }

    /// **Gives up the cut pass this program holds** (ABI 80): its marks are dropped and its seat's next prompt step runs
    /// from the first layer. Called wherever a word moves the seat (its release, a new request on it).
    pub(crate) fn gemma4_drop_cut(&mut self) {
        if let ProgramPart::Gemma4(part) = &mut self.program {
            part.cut = None;
            if let Some(engine) = part.engine.as_mut() {
                engine.drop_cut();
            }
        }
    }

    /// **Gives up the cut pass of `seat`** (ABI 80), where the cut is that seat's: a word moved the seat. An engine's
    /// record the program holds no cut for is nobody's, and is dropped too.
    pub(crate) fn gemma4_drop_cut_of(&mut self, seat: usize) {
        if matches!(&self.program, ProgramPart::Gemma4(part)
            if part.cut.as_ref().is_none_or(|cut| cut.seat == seat))
        {
            self.gemma4_drop_cut();
        }
    }

    /// **Puts a cut taken for a step back** (ABI 80): the step was refused before the program ran, so the same call
    /// goes on with it.
    fn gemma4_keep_cut(&mut self, held: Option<SeatCut>) {
        if let (Some(cut), ProgramPart::Gemma4(part)) = (held, &mut self.program) {
            part.cut = Some(cut);
        }
    }

    /// **Whether this program or its engine holds a cut pass** (ABI 80), for the card tests.
    #[cfg(test)]
    pub(crate) fn gemma4_holds_cut(&self) -> (bool, bool) {
        match &self.program {
            ProgramPart::Gemma4(part) => (
                part.cut.is_some(),
                part.engine
                    .as_ref()
                    .is_some_and(|engine| engine.holds_cut()),
            ),
            _ => (false, false),
        }
    }

    /// **Sets the cut budget of the `prefill_rows` about to run** (ABI 80), `None` after it.
    pub(crate) fn set_prompt_cut(&mut self, budget: Option<std::time::Duration>) {
        if let ProgramPart::Gemma4(part) = &mut self.program {
            part.prompt_cut = budget;
        }
    }

    /// **The blocks each of `seat`'s lanes holds**, in lane order: what a cut pass wrote its first layers' rows into.
    fn gemma4_seat_blocks(&self, seat: usize) -> Vec<Vec<u32>> {
        (0..self.pool.lanes.lanes())
            .map(|lane| {
                let region = self.pool.lanes.region(seat, lane);
                self.pool
                    .table
                    .held(region)
                    .and_then(|held| self.pool.table.region_blocks(region, held))
                    .unwrap_or_default()
            })
            .collect()
    }

    /// **The regions of `seat`'s lanes**, in lane order (the seat itself on a pool of one lane).
    pub(super) fn lane_regions(&self, seat: usize) -> Vec<usize> {
        (0..self.pool.lanes.lanes())
            .map(|lane| self.pool.lanes.region(seat, lane))
            .collect()
    }

    /// **Drops the rings of passes that ran to their marks** (`RingMarks::commit`: a stale mark drops nothing and
    /// refuses nothing), each moved row sent to the card's table. Called only where no chained pass is on the card, so
    /// no pass in flight reads a row a drop moves, and after the passes' effects: a failure is kept as the engine's ring
    /// fault, which refuses every later step by name ([`Self::gemma4_prepare`]), and never takes the passes' answers.
    pub(super) fn drop_after_effect(&mut self, marks: Vec<tenta_pool_runtime::LaneMark>) {
        if marks.is_empty() {
            return;
        }
        let committed = {
            let ProgramPart::Gemma4(part) = &mut self.program else {
                return;
            };
            let tenta_pool_runtime::SeatPool { table, lanes, .. } = &mut self.pool;
            match table {
                tenta_cache::kv_table::KvTable::Whole(table) => {
                    part.rings.commit(lanes, table, marks)
                }
                _ => Err(Self::not_one_table()),
            }
        };
        let sent = committed.and_then(|rows| {
            for row in rows {
                let region = row.region();
                let _ = self.send_row(region, row)?;
            }
            Ok(())
        });
        if let Err(error) = sent
            && let ProgramPart::Gemma4(part) = &mut self.program
        {
            eprintln!("tenta-backend-amd gemma4_ring_fault {error}");
            part.rings.fault_with(&error);
        }
    }

    /// **Whether a pass over `rows` (each a seat, the position its rows begin at and the position they reach) maps a
    /// block some lane of its seat does not hold yet** ([`Self::pass_takes_room`] for Gemma 4): each lane is read from its
    /// own head, as [`Self::lane_tables`] maps it. A pass that maps no new block cannot be refused for room; one that
    /// does is rehearsed on every rank of a group. A seat this engine does not hold answers `true`: its own pass refuses.
    pub(crate) fn gemma4_maps_new_blocks(&self, rows: &[(usize, usize, usize)]) -> bool {
        rows.iter().any(|&(seat, _, reach)| {
            if seat >= self.sequences {
                return true;
            }
            (0..self.pool.lanes.lanes()).any(|lane| {
                let region = self.pool.lanes.region(seat, lane);
                let block = self.geometry.block_positions();
                let from = self.pool.lanes.origin(seat, lane) * block;
                let needed = reach.saturating_sub(from).div_ceil(block);
                self.pool
                    .table
                    .held(region)
                    .map_or(true, |held| needed > held)
            })
        })
    }

    /// **The table rows of each of `seat`'s lanes a pass reads through `positions`**, each lane mapped through its own
    /// positions from its head (`SeatLanes::map_and_rows`) and its row sent, answered as the address the program reads
    /// position `p` at entry `p / 16` from: the lane's row based its origin's entries before it. A pool of one lane
    /// maps its seat's row as every other program does ([`Self::row_for`]).
    pub(super) fn lane_tables(
        &mut self,
        seat: Seat,
        first: usize,
        positions: usize,
    ) -> io::Result<Vec<u64>> {
        if self.pool.lanes.lanes() == 1 {
            return Ok(vec![
                self.row_for(seat, Claim::stage(first, positions - first))?
                    .0,
            ]);
        }
        let index = seat.index();
        if index >= self.sequences {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a stage names a cache region this engine does not hold",
            ));
        }
        let short: usize = (0..self.pool.lanes.lanes())
            .map(|lane| {
                let region = self.pool.lanes.region(index, lane);
                let from = self.pool.lanes.origin(index, lane) * self.geometry.block_positions();
                self.blocks_short_of(region, positions.saturating_sub(from))
            })
            .sum();
        if short > 0 && self.pool.extents.is_some() {
            let _ = self.back_on_demand(short)?;
        }
        let mapped = {
            let tenta_pool_runtime::SeatPool { table, lanes, .. } = &mut self.pool;
            let tenta_cache::kv_table::KvTable::Whole(table) = table else {
                return Err(Self::not_one_table());
            };
            lanes.map_and_rows(table, index, positions)
        };
        let rows = match mapped {
            Ok(rows) => rows,
            Err(refusal) => {
                let region = self.pool.lanes.region(index, 0);
                return Err(self.mapping_refusal(region, positions, refusal));
            }
        };
        let changed = rows.iter().any(|row| row.to_send().is_some());
        let mut tables = Vec::with_capacity(rows.len());
        for (lane, row) in rows.into_iter().enumerate() {
            let region = self.pool.lanes.region(index, lane);
            let origin = self.pool.lanes.origin(index, lane) as u64;
            // (a lane cut by key heads in a sliced group's table is read through the tiled table, `s` entries a block)
            let at = row.at();
            let address = self.send_row(region, row)?.0;
            let (address, tiles) = self
                .tiled_lane_row(region, at, lane)?
                .unwrap_or((address, 1));
            tables.push(address - origin * 4 * tiles);
        }
        // **a staged seat's full lanes read their rows through the staged table** (the dense engine's rule,
        // `staged_or`, over every full lane at once: their tier blocks share the window); its rings, never staged,
        // keep their mapped rows, and any other seat every row
        let full: Vec<usize> = (0..self.pool.lanes.lanes())
            .filter(|lane| self.pool.lanes.window(*lane).is_none())
            .collect();
        let regions: Vec<usize> = full
            .iter()
            .map(|lane| self.pool.lanes.region(index, *lane))
            .collect();
        if let Some(stage) = self.kv_stage.as_mut()
            && !regions.is_empty()
            && regions
                .iter()
                .all(|region| self.pool.table.is_staged(*region))
        {
            let staged = match (changed, stage.kept_rows()) {
                (false, Some(kept)) if kept.len() == regions.len() => Some(kept),
                _ => crate::kernels::schedule::kv_stage::staged_rows_of(
                    &self.pool.table,
                    self.transfer.stage_window(),
                    Some(stage),
                    &regions,
                )?,
            };
            for (lane, row) in full.iter().zip(staged.into_iter().flatten()) {
                let origin = self.pool.lanes.origin(index, *lane) as u64;
                tables[*lane] = row.0 - origin * 4;
            }
        }
        Ok(tables)
    }

    /// **The pool as Gemma 4's program reads it**: the engine's arenas, a row a position.
    fn gemma4_view(&self) -> Gemma4PoolView {
        Gemma4PoolView {
            keys: self.key_cache.iter().map(CacheArena::va).collect(),
            values: self.value_cache.iter().map(CacheArena::va).collect(),
            // (a pool row the programs address is the model's row: a sliced group's geometry counts `1/s` of it a
            // position, its block sixteen rows)
            row_bytes: self.cache.dense_rows().0.bytes(
                self.geometry.row_elements() * self.geometry.block_positions() / KV_BLOCK_POSITIONS,
            ) as u64,
            tiles: self
                .tiled_table
                .as_ref()
                .map(TiledTable::lane_tiles)
                .unwrap_or_default(),
            codes: self.cache.fixed_key_scale,
        }
    }

    /// **[`Self::gemma4_step_drawn`]'s preparation of `runs`**: each seat's blocks before this step maps anything,
    /// the pass's room made and every row mapped through its reach, then each run as the program reads it.
    fn gemma4_prepare<'t>(
        &mut self,
        runs: &[(Seat, &'t [u32], usize, RowsRead)],
    ) -> io::Result<Vec<Gemma4Run<'t>>> {
        if !matches!(&self.program, ProgramPart::Gemma4(part) if part.engine.is_some()) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this dense engine runs no resident Gemma 4 program",
            ));
        }
        // **a ring's drop that failed after its pass refuses every later step**, before any effect
        if let ProgramPart::Gemma4(part) = &self.program
            && let Some(fault) = part.rings.fault()
        {
            return Err(io::Error::other(format!(
                "a ring's head did not drop after a pass that ran, so the card's table rows may not be the host's: {fault}"
            )));
        }
        // **what each seat holds before this step maps anything**: its mapped blocks' positions, so a run that starts
        // past them is refused by the program and never reads a block no step wrote
        let held: Vec<usize> = runs
            .iter()
            .map(|&(seat, ..)| {
                self.table()
                    .and_then(|table| {
                        self.pool
                            .lanes
                            .held_end(table, seat.index())
                            .map_err(io::Error::other)
                    })
                    .map(|blocks| blocks * self.geometry.block_positions())
            })
            .collect::<io::Result<_>>()?;
        // **a seat of ring lanes steps only where its rings hold the window it reads** (decision 6), and a run of it
        // writes at most the rows its rings are bound for (decision 4)
        if self.pool.lanes.lanes() > 1 {
            for &(seat, tokens, first, _) in runs {
                if !self.pool.lanes.stands_at(seat.index(), first) {
                    return Err(crate::kernels::schedule::step_refused(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "a Gemma 4 step of seat {} at {first} reads a window its rings dropped",
                            seat.index()
                        ),
                    )));
                }
                if tokens.len() > self.pool.lanes.widest_word() {
                    return Err(crate::kernels::schedule::step_refused(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "a Gemma 4 run of {} rows past the {} its rings are bound for",
                            tokens.len(),
                            self.pool.lanes.widest_word()
                        ),
                    )));
                }
            }
        }
        // refused before a block is mapped, so a refused run leaves its seat holding what it held
        if runs
            .iter()
            .zip(&held)
            .any(|(&(_, _, first, _), &held)| first > held)
        {
            return Err(crate::kernels::schedule::step_refused(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a Gemma 4 run starting past what its seat holds",
            )));
        }
        // **a decoding seat's rings are promised at the decode word** (`SeatLanes::words_of_runs`): a decode run lowers
        // the promise once the rings' heads dropped there, a prompt run asks the prompt word's back; a refusal is an
        // ordinary `BUSY` that changed no seat's word. A step is a prompt word's or a decoder's, never both: the program is
        // told which before the step ([`Self::gemma4_prefill_span`])
        if self.pool.lanes.lanes() > 1 {
            let kind = match &self.program {
                ProgramPart::Gemma4(part)
                    if part
                        .engine
                        .as_ref()
                        .is_some_and(|engine| engine.prompt_word) =>
                {
                    tenta_pool_runtime::RunKind::Prompt
                }
                _ => tenta_pool_runtime::RunKind::Decode,
            };
            let worded: Vec<(usize, usize, tenta_pool_runtime::RunKind)> = runs
                .iter()
                .map(|&(seat, tokens, ..)| (seat.index(), tokens.len(), kind))
                .collect();
            // **a raise the backed blocks cannot hold backs what it lacks and is asked again, as a promise is**
            // (`promise_backed`, at most once a run: each refusal names one seat's lack). Without it a verify run past the
            // decode word was refused on a card with 60,000 free blocks, every round (Gemma 4 12B, 2026-12-26: 233 rounds)
            let asks = if self.pool.extents.is_some() {
                worded.len()
            } else {
                0
            };
            let refused = tenta_pool_runtime::promise_backed(
                self,
                asks,
                |engine| {
                    let tenta_pool_runtime::SeatPool { table, lanes, .. } = &mut engine.pool;
                    let tenta_cache::kv_table::KvTable::Whole(table) = table else {
                        return Err(Self::not_one_table());
                    };
                    tenta_schedule::seat::shortfall(lanes.words_of_runs(table, &worded))
                },
                |engine, blocks| {
                    let limit = engine.pool.table.block_limit();
                    let started = std::time::Instant::now();
                    let _ = engine.back_on_demand(blocks)?;
                    let grew = engine.pool.table.block_limit().saturating_sub(limit);
                    // (rare, and inside a round of every seat: said, so a long round can be traced to it)
                    eprintln!(
                        "tenta serve ring_backed runs={} lacked={blocks} backed={grew} ms={:.2}",
                        worded.len(),
                        started.elapsed().as_secs_f64() * 1e3
                    );
                    Ok(grew > 0)
                },
            )?;
            if let Some((wanted, free)) = refused {
                let refusal = tenta_cache::CapacityRefusal::PoolExhausted { wanted, free };
                let (seat, rows) = worded
                    .first()
                    .map_or((0, 0), |&(seat, rows, _)| (seat, rows));
                let region = self.pool.lanes.region(seat, 0);
                return Err(self.mapping_refusal(region, rows, refusal));
            }
        }
        let ready: Vec<(Seat, usize, usize)> = runs
            .iter()
            .map(|&(seat, tokens, first, _)| (seat, first, first + tokens.len()))
            .collect();
        // **a rehearsal maps every lane's rows too** (the ordinary `BUSY` contract of an in-process group,
        // `plugin::tensor::rehearse_dense_cards`): Gemma 4's room is taken where its lanes map, past the store's word, so a
        // rehearsal that answered before them would let a rank refuse for room after another rank met; mapped here, the
        // pass that follows on every rank finds its rows mapped (a refusal maps nothing of that seat, and every seat
        // before it keeps its rows, as a refused rehearsal's do)
        let rehearsal = std::mem::take(&mut self.rehearse_next);
        self.ready_rows(&ready)?;
        if rehearsal {
            for &(seat, first, reach) in &ready {
                let _tables = self.lane_tables(seat, first, reach)?;
            }
            return Err(io::Error::other(crate::kernels::schedule::Rehearsed));
        }
        let mut stepped = Vec::with_capacity(runs.len());
        for (&(seat, tokens, first, logits), held) in runs.iter().zip(held) {
            let tables = self.lane_tables(seat, first, first + tokens.len())?;
            stepped.push(Gemma4Run {
                tables,
                held,
                mapped: first + tokens.len(),
                tokens,
                first,
                logits,
            });
        }
        Ok(stepped)
    }

    /// **Queues a decode step of Gemma 4's program behind the chained passes on the card** (ABI 44 group 41; its sampled
    /// rows ABI 70's): `tokens[i]` on `streams[i]`, whose `sources[i]` is the row of the pass before it whose pick the
    /// row reads, or `CHAIN_SOURCE_NONE` for its own token, picked by `draws[i]` (greedy, or sampled under its
    /// parameters); the admission and the preparation of [`Self::gemma4_decode_drawn`], then the program's pass left
    /// on the card ([`Gemma4Engine::chained_submit`]). A pass that
    /// makes room on the card (a block filled back or spilled), or reads the staged seat's tier, is not chained: it
    /// waits for an ordinary step.
    ///
    /// # Errors
    /// [`ChainRefused::Refused`] with nothing on the card (an ordinary `BUSY` among them), or
    /// [`ChainRefused::Failed`] when the submission failed.
    pub(crate) fn gemma4_chained_submit(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        sources: &[u32],
        draws: &[crate::kernels::gemma4::RowDraw],
    ) -> Result<(), crate::kernels::schedule::ChainRefused> {
        use crate::kernels::schedule::ChainRefused;
        let busy = |reason: &str| {
            ChainRefused::Refused(io::Error::new(
                io::ErrorKind::ResourceBusy,
                reason.to_owned(),
            ))
        };
        if tokens.len() != streams.len()
            || sources.len() != streams.len()
            || draws.len() != streams.len()
            || tokens.is_empty()
        {
            return Err(ChainRefused::Refused(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a chained step carries one token, one stream, one source and one draw a row",
            )));
        }
        if let Some(staged) = self.pool.staged_seat()
            && streams
                .iter()
                .any(|stream| stream.region as usize == staged)
        {
            return Err(busy("a staged seat's step reads the disk tier"));
        }
        let rows: Vec<(usize, usize, usize)> = streams
            .iter()
            .map(|stream| {
                let position = stream.position as usize;
                (stream.region as usize, position, position + 1)
            })
            .collect();
        if self.pass_takes_room(&rows) {
            return Err(busy("a step that makes its room on the card"));
        }
        for stream in streams {
            self.admit_unfrozen(stream.region as usize, stream.position as usize)
                .map_err(ChainRefused::Refused)?;
        }
        // **a seat with a ring breaks its chain once a block** (decision 4's `C`): its rings drop only once the chain
        // has drained, so the host drains it and steps on
        if let ProgramPart::Gemma4(part) = &self.program
            && part.rings.chain_refused(
                &self.pool.lanes,
                streams.iter().map(|stream| stream.region as usize),
            )
        {
            return Err(busy("a seat with a ring drains its chain once a block"));
        }
        let runs: Vec<(Seat, &[u32], usize, RowsRead)> = tokens
            .iter()
            .zip(streams)
            .map(|(token, stream)| {
                (
                    Seat::admitted(stream.region as usize),
                    std::slice::from_ref(token),
                    stream.position as usize,
                    RowsRead::Last,
                )
            })
            .collect();
        let stepped = self.gemma4_prepare(&runs).map_err(ChainRefused::Refused)?;
        if self
            .kv_stage
            .as_mut()
            .and_then(crate::kernels::schedule::kv_stage::KvStage::take_pass)
            .is_some()
        {
            return Err(busy("a staged seat's step reads the disk tier"));
        }
        let view = self.gemma4_view();
        // **a rank's chained pass is its group's** (ABI 44 group 41): the card's group state is lent to the program for
        // the submission, as for a step, and taken back whatever it answered
        let group = self.tensor.take();
        let engine = match self.gemma4_engine() {
            Ok(engine) => engine,
            Err(error) => {
                self.tensor = group;
                return Err(ChainRefused::Refused(error));
            }
        };
        engine.group = group;
        // a chained pass captures for Gemma 4's drafter as a step does, appended at its collect
        engine.name_run_seats(
            streams
                .iter()
                .map(|stream| stream.region as usize)
                .collect(),
        );
        let submitted = engine.chained_submit(&view, &stepped, sources, draws);
        let group = engine.group.take();
        self.tensor = group;
        submitted?;
        let seats: Vec<usize> = streams
            .iter()
            .flat_map(|stream| self.lane_regions(stream.region as usize))
            .collect();
        self.pool.note_stepped(&seats);
        // **the pass's marks, taken at its submit** (decision 3), kept with it until the chain drains
        let marks = tenta_pool_runtime::RingMarks::take(
            &mut self.pool.lanes,
            streams
                .iter()
                .map(|stream| (stream.region as usize, stream.position as usize)),
        );
        if let ProgramPart::Gemma4(part) = &mut self.program {
            part.rings
                .submitted(marks, streams.iter().map(|stream| stream.region as usize));
        }
        Ok(())
    }

    /// **Why this rank of a Gemma 4 group cannot chain a round over `streams` now** (ABI 44 group 41), asked of every rank
    /// before any rank meets the others (a rank that refused after another met would break the group): the refusals of
    /// [`Self::gemma4_chained_submit`] that read this card's state, and the group's own (`TensorState::chain_refusal`).
    /// `None` where it can; every refusal is an ordinary `BUSY`, and the host runs the round unchained.
    pub(crate) fn gemma4_chain_refusal(&self, streams: &[BatchStream]) -> Option<String> {
        let ProgramPart::Gemma4(part) = &self.program else {
            return Some("this dense engine runs no resident Gemma 4 program".to_owned());
        };
        let Some(engine) = part.engine.as_ref() else {
            return Some("the Gemma 4 program left this engine".to_owned());
        };
        if engine.chained_in_flight() == crate::kernels::whisper_runner::CHAIN_LANES {
            return Some("every chained lane holds a pass on the card".to_owned());
        }
        // a seat that drafts takes no chained step (`Gemma4Drafter::chain_refusal`)
        if let Some(drafter) = engine.dflash()
            && let Some(reason) = streams.iter().find_map(|stream| {
                drafter.chain_refusal(
                    stream.region as usize,
                    stream.position as usize,
                    engine.chained_in_flight(),
                )
            })
        {
            return Some(reason.to_owned());
        }
        if engine.ranks() > 1 {
            match self.tensor.as_ref() {
                None => return Some("a Gemma 4 rank's chained pass outside its group".to_owned()),
                Some(group) => {
                    if let Some(reason) = group.chain_refusal() {
                        return Some(reason.to_owned());
                    }
                }
            }
        }
        if let Some(staged) = self.pool.staged_seat()
            && streams
                .iter()
                .any(|stream| stream.region as usize == staged)
        {
            return Some("a staged seat's step reads the disk tier".to_owned());
        }
        let rows: Vec<(usize, usize, usize)> = streams
            .iter()
            .map(|stream| {
                let position = stream.position as usize;
                (stream.region as usize, position, position + 1)
            })
            .collect();
        if self.pass_takes_room(&rows) {
            return Some("a step that makes its room on the card".to_owned());
        }
        for stream in streams {
            if let Err(error) =
                self.admit_unfrozen(stream.region as usize, stream.position as usize)
            {
                return Some(error.to_string());
            }
        }
        if part.rings.chain_refused(
            &self.pool.lanes,
            streams.iter().map(|stream| stream.region as usize),
        ) {
            return Some("a seat with a ring drains its chain once a block".to_owned());
        }
        None
    }

    /// **Waits for the oldest chained pass of Gemma 4's program and reads its picks** ([`Gemma4Engine::complete_chained`]).
    ///
    /// # Errors
    /// No program, no pass on the card, a wait that fails, or a pick that does not name its word.
    pub(crate) fn gemma4_complete_chained(
        &mut self,
    ) -> io::Result<(Vec<crate::kernels::gemma4::Picked>, Duration)> {
        let mut completed = self.gemma4_engine()?.complete_chained();
        // a handoff whose wait failed left its record: the picks it read are no answer
        if completed.is_ok()
            && let Some(refusal) = self.tensor_flag_refusal()
        {
            completed = Err(refusal);
        }
        // (a pass that did not complete commits nothing: its marks go with it, and with the chain's where none is left);
        // **the chain drained: the passes it ran commit their marks** (decision 3: no pass on the card reads a row a
        // drop moves now)
        let drained = self.gemma4_chained_in_flight() == 0;
        let marks = match &mut self.program {
            ProgramPart::Gemma4(part) => part.rings.completed(completed.is_ok(), drained),
            _ => Vec::new(),
        };
        self.drop_after_effect(marks);
        completed
    }

    /// **The chained passes of Gemma 4's program on the card**: none for an engine that runs another program.
    pub(crate) fn gemma4_chained_in_flight(&self) -> usize {
        match &self.program {
            ProgramPart::Gemma4(part) => part
                .engine
                .as_ref()
                .map_or(0, Gemma4Engine::chained_in_flight),
            _ => 0,
        }
    }

    /// **Whether the chained pass at `at` of Gemma 4's program has completed** ([`Gemma4Engine::chained_done`]).
    ///
    /// # Errors
    /// A signal that cannot be read.
    pub(crate) fn gemma4_chained_done(&self, at: usize) -> io::Result<bool> {
        match &self.program {
            ProgramPart::Gemma4(part) => part
                .engine
                .as_ref()
                .map_or(Ok(true), |engine| engine.chained_done(at)),
            _ => Ok(true),
        }
    }

    /// **Each seat's prompt end in the call under way reaches Gemma 4's drafter** (ABI 48): a prompt past where a lone
    /// request last stopped drafting builds no context (`tenta_pool_runtime::draft_contexts::LongVerdict`). Nothing for an
    /// engine that runs no drafter.
    pub(crate) fn set_gemma4_prompt_ends(&mut self, ends: &[(usize, usize)]) {
        if let Ok(engine) = self.gemma4_engine()
            && let Some(drafter) = engine.dflash_mut()
        {
            drafter.set_prompt_ends(ends);
        }
    }

    /// The resident Gemma 4 program of this engine.
    fn gemma4_engine(&mut self) -> io::Result<&mut Gemma4Engine> {
        match &mut self.program {
            ProgramPart::Gemma4(part) => part
                .engine
                .as_mut()
                .ok_or_else(|| io::Error::other("the Gemma 4 program left this engine")),
            _ => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this dense engine runs no resident Gemma 4 program",
            )),
        }
    }

    /// **What Gemma 4's prompt pass computes** (the effective plan's prompt part), `None` for an engine that runs no
    /// resident Gemma 4 program.
    pub(crate) fn gemma4_prompt_outcome(&self) -> Option<crate::kernels::precision::Outcome> {
        match &self.program {
            ProgramPart::Gemma4(part) => part.engine.as_ref().map(Gemma4Engine::prompt_outcome),
            _ => None,
        }
    }

    /// **Whether Gemma 4's prompt waves walk their full layers on the eight-bit products** (ADR-0016 amendment of
    /// 2026-12-10) over a pool of the FP8 cache (`codes`): `false` for an engine that runs no resident Gemma 4 program.
    pub(crate) fn gemma4_eight_bit_attention(&self, codes: bool) -> bool {
        match &self.program {
            ProgramPart::Gemma4(part) => part
                .engine
                .as_ref()
                .is_some_and(|engine| engine.eight_bit_attention(codes)),
            _ => false,
        }
    }

    /// **Whether this engine runs Gemma 4's program**: the dense entry points the plugin steps through answer by it.
    pub(crate) const fn runs_gemma4(&self) -> bool {
        matches!(self.program, ProgramPart::Gemma4(_))
    }

    /// Gemma 4's program on this card, where this engine runs it (read only).
    pub(crate) fn gemma4_program(&self) -> Option<&crate::kernels::gemma4::Gemma4Engine> {
        match &self.program {
            ProgramPart::Gemma4(part) => part.engine.as_ref(),
            _ => None,
        }
    }

    /// **Gemma 4's program on this card**, where this engine runs it (its drafter's road, ADR-0016 amendment of
    /// 2026-12-07).
    pub(crate) fn gemma4_program_mut(
        &mut self,
    ) -> Option<&mut crate::kernels::gemma4::Gemma4Engine> {
        match &mut self.program {
            ProgramPart::Gemma4(part) => part.engine.as_mut(),
            _ => None,
        }
    }

    /// **Runs a draft plan of a rank's share of Gemma 4's drafter in its group** (the drafter split by key heads,
    /// `Gemma4Engine::run_draft`): the card's group state lent to the program for the draft, as for a step, so each pass
    /// opens its frame, and taken back whatever the draft answered.
    ///
    /// # Errors
    ///
    /// No Gemma 4 program here, or the draft's refusal.
    pub(crate) fn gemma4_group_run_draft(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
        plan: tenta_pool_runtime::draft_contexts::DraftPlan,
    ) -> io::Result<Vec<Vec<u32>>> {
        let ProgramPart::Gemma4(part) = &mut self.program else {
            return Err(io::Error::other(
                "this dense engine runs no Gemma 4 program",
            ));
        };
        let engine = part
            .engine
            .as_mut()
            .ok_or_else(|| io::Error::other("the Gemma 4 program left this engine"))?;
        engine.group = self.tensor.take();
        let answered = engine.run_draft(requests, want, plan);
        self.tensor = engine.group.take();
        answered
    }

    /// **Attaches Gemma 4's drafter to this engine's program**, its context pool drawing on the card's one byte budget
    /// where the model is whole on this card (each extent a record of `P`, the coordinator's design of 2026-12-08), and
    /// backed whole beside a target with no budget or one that backs its own pool whole (a stage, a rank, a member).
    ///
    /// # Errors
    ///
    /// No Gemma 4 program here, an extent the card refuses where the pool is backed whole, or the program's refusal.
    pub(crate) fn attach_gemma4_dflash(
        &mut self,
        mut drafter: Box<crate::kernels::gemma4::dflash::Gemma4Drafter>,
    ) -> io::Result<()> {
        // (a stage, a rank and a member back their pools whole at the cut: their drafter's pool is backed whole too, the
        // host pricing it in its attach bytes, `dflash_unlent_device_bytes`)
        let ledger = self
            .pool_ledger
            .clone()
            .filter(|_| self.whole_on_one_card());
        let Some(program) = self.gemma4_program_mut() else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this dense engine runs no resident Gemma 4 program",
            ));
        };
        drafter.draw_contexts_on(ledger)?;
        program.attach_dflash(drafter)
    }

    /// **The bytes of `P` the drafter's contexts of the promised seats still want mapped** (the one-pool rule of
    /// 2026-12-08: a drafting seat's context is promised with its blocks): each seat's promised positions (`granted`,
    /// lane zero's region) through the drafter's shared demand (`DraftContexts::promised_extents`). Zero where the model is not whole on this card (the pool is backed whole there) or no
    /// drafter is attached.
    pub(crate) fn drafter_records_wanted(&self) -> u64 {
        if !self.whole_on_one_card() {
            return 0;
        }
        let ProgramPart::Gemma4(part) = &self.program else {
            return 0;
        };
        part.engine
            .as_ref()
            .and_then(crate::kernels::gemma4::Gemma4Engine::dflash)
            .map_or(0, |drafter| {
                drafter.record_bytes_wanted(self.promised_positions())
            })
    }

    /// Every seat's promised positions (lane zero's region's grant), in seat order.
    fn promised_positions(&self) -> Vec<usize> {
        let lanes = &self.pool.lanes;
        (0..lanes.seats())
            .map(|seat| {
                self.pool
                    .granted
                    .get(lanes.region(seat, 0))
                    .copied()
                    .unwrap_or(0)
            })
            .collect()
    }

    /// **Backs the drafter's contexts of the promised seats now** (at a promise, so no pass maps them): `false` where the
    /// budget refused an extent. `true` where the model is not whole on this card or no drafter is attached.
    pub(crate) fn back_promised_contexts(&mut self) -> bool {
        if !self.whole_on_one_card() {
            return true;
        }
        let promised = self.promised_positions();
        self.gemma4_program_mut()
            .and_then(crate::kernels::gemma4::Gemma4Engine::dflash_mut)
            .is_none_or(|drafter| drafter.back_promised(promised))
    }

    /// **The drafter's context extents no block holds, given back** (a room road's give, beside the pass scratch's): the
    /// bytes they held.
    pub(crate) fn give_back_drafter_extents(&mut self) -> u64 {
        if !self.whole_on_one_card() {
            return 0;
        }
        let Some(drafter) = self
            .gemma4_program_mut()
            .and_then(crate::kernels::gemma4::Gemma4Engine::dflash_mut)
        else {
            return 0;
        };
        let bytes = drafter.spare_context_bytes();
        if bytes > 0 {
            drafter.settle();
            drafter.give_back_spare_extents(0);
        }
        bytes
    }

    /// The bytes of `P` the drafter's backed context extents no block holds take.
    pub(crate) fn drafter_spare_bytes(&self) -> u64 {
        let ProgramPart::Gemma4(part) = &self.program else {
            return 0;
        };
        part.engine
            .as_ref()
            .and_then(crate::kernels::gemma4::Gemma4Engine::dflash)
            .map_or(
                0,
                crate::kernels::gemma4::dflash::Gemma4Drafter::spare_context_bytes,
            )
    }

    /// **Whether Gemma 4's drafter proposes nothing in this round** (`gemma4::gemma4_draft_seats_at_most`, the measured
    /// row of the layers' encoding): more seats ran in one of the last steps than the row's count
    /// (`Gemma4Engine::live_seats`). A seat the host keeps warm between requests runs in none and is not counted (NVIDIA's
    /// lesson of `DRAFT_SEAT_LIMIT`; a count of promised seats counted them, and held the one card plain at 8 clients).
    pub(crate) fn gemma4_drafts_nothing(&self) -> bool {
        let ProgramPart::Gemma4(part) = &self.program else {
            return false;
        };
        part.engine
            .as_ref()
            .is_some_and(crate::kernels::gemma4::Gemma4Engine::past_draft_line)
    }

    /// **The prompt words a lone run of one seat may join into one pass** (the ADR-0013 amendment of 2026-12-08): the
    /// host's word `W` and the widest run the seat's rings may be promised for, where that is wider (a whole card's
    /// FP8 prompt, `SeatLanes::widen`); `None` for every other program and pool, and for a word that is not a whole
    /// wave (two narrower words joined would run the FP8 products, where each alone runs the exact ones).
    pub(crate) fn joined_prompt_words(&self) -> Option<(usize, usize)> {
        let (word, widest) = (self.pool.lanes.word_rows(), self.pool.lanes.widest_word());
        (self.runs_gemma4()
            && self.pool.lanes.lanes() > 1
            && word == GEMMA4_WAVE_ROWS
            && widest > word)
            .then_some((word, widest))
    }

    /// **Whether `seat`'s rings are promised for a joined run of `rows` rows now** (`SeatLanes::word_of_run`, the very
    /// promise the joined pass asks before it maps a block, `words_of_runs` in [`Self::gemma4_prepare`]): asked before a
    /// pair is offered, so a pool short of the wide word's ring blocks runs the words one a pass with no refused word a
    /// pair. A 120K prompt's promise holds nearly the whole card, and its rings' wider word was refused at every pair
    /// (420 refused joins, `evidence/TF-P02-104/gemma4-31b-amd-120k-pairs-20261208.md`). A granted promise stays: the
    /// joined pass then asks nothing more, and the next one-word run lowers it once the rings dropped there.
    pub(crate) fn promises_joined_run(&mut self, seat: usize, rows: usize) -> bool {
        if seat >= self.sequences {
            return false;
        }
        let tenta_pool_runtime::SeatPool { table, lanes, .. } = &mut self.pool;
        let tenta_cache::kv_table::KvTable::Whole(table) = table else {
            return false;
        };
        lanes
            .word_of_run(table, seat, rows, tenta_pool_runtime::RunKind::Prompt)
            .is_ok()
    }

    /// **[`Self::prefill_span`] for Gemma 4**: the prompt `tokens` at `base` of the selected seat as one step of the
    /// program (it runs a prompt of any length in its own waves), no written block of a published prefix overwritten,
    /// the last row answered where `decide` asks for it.
    pub(super) fn gemma4_prefill_span(
        &mut self,
        tokens: &[u32],
        base: usize,
        decide: bool,
    ) -> io::Result<(Option<Vec<f32>>, Duration)> {
        let seat = self.active_sequence;
        self.admit_unfrozen(seat.index(), base)?;
        let began = std::time::Instant::now();
        // **a ring's prompt word is one piece** (decision 4): a word wider than the widest its rings may be promised for
        // (`W`, or a lone run's joined words, `SeatLanes::widest_word`) is the host's composition error, refused by name
        // before any effect (`INVALID`, never the room's `BUSY`): pieces committed one by one would drop the rings below
        // the word's base, where the host's retry of a later piece's wait cannot stand
        if self.pool.lanes.lanes() > 1 && tokens.len() > self.pool.lanes.widest_word() {
            return Err(io::Error::other(
                crate::plugin::AmdPluginRefusal::MalformedStepPayload(
                    "a Gemma 4 prompt word wider than its rings' piece",
                ),
            ));
        }
        let read = if decide {
            RowsRead::Last
        } else {
            RowsRead::None
        };
        // **a prompt word's rows read the FP8 prompt products** where the model's precision names them (ADR-0016
        // amendment of 2026-12-07); the mark is taken off whatever the step answered
        self.gemma4_engine()?.prompt_word = true;
        let stepped = self.gemma4_step(&[(seat, tokens, base, read)]);
        if let Ok(engine) = self.gemma4_engine() {
            engine.prompt_word = false;
        }
        let mut rows = stepped?;
        Ok((rows.pop().flatten(), began.elapsed()))
    }

    /// **[`Self::decode_step_logits_into`] for Gemma 4**: one token at `position` of the selected seat, its row into
    /// `into`.
    pub(super) fn gemma4_decode_into(
        &mut self,
        token: u32,
        position: usize,
        into: &mut [f32],
    ) -> io::Result<Duration> {
        let seat = self.active_sequence;
        self.admit_unfrozen(seat.index(), position)?;
        let began = std::time::Instant::now();
        let row = self
            .gemma4_step(&[(seat, std::slice::from_ref(&token), position, RowsRead::Last)])?
            .pop()
            .flatten()
            .ok_or_else(|| io::Error::other("a Gemma 4 decode answered no row"))?;
        if row.len() != into.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a row destination that is not one vocabulary wide",
            ));
        }
        into.copy_from_slice(&row);
        Ok(began.elapsed())
    }

    /// **[`Self::decode_batch`] for Gemma 4**: one token a stream, each at its own seat and position, as one step of
    /// the program; the rows wait for the batched head's readers ([`Self::gemma4_take_rows`]).
    pub(super) fn gemma4_decode_batch(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
    ) -> io::Result<Duration> {
        let began = std::time::Instant::now();
        self.gemma4_decode_drawn(tokens, streams, &[])?;
        Ok(began.elapsed())
    }

    /// **[`Self::gemma4_decode_batch`] with each stream's row answered as `draws` says** (one a stream; none answers
    /// every row whole): the rows answered whole wait for the batched head's readers ([`Self::gemma4_take_rows`]), the
    /// picks made on the card come back in the streams' order.
    pub(crate) fn gemma4_decode_drawn(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        draws: &[RowDraw],
    ) -> io::Result<Vec<Picked>> {
        if tokens.len() != streams.len() || tokens.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a batched decode of one token a stream",
            ));
        }
        for stream in streams {
            self.admit_unfrozen(stream.region as usize, stream.position as usize)?;
        }
        let runs: Vec<(Seat, &[u32], usize, RowsRead)> = tokens
            .iter()
            .zip(streams)
            .map(|(token, stream)| {
                (
                    Seat::admitted(stream.region as usize),
                    std::slice::from_ref(token),
                    stream.position as usize,
                    RowsRead::Last,
                )
            })
            .collect();
        let (rows, picked) = self.gemma4_step_drawn(&runs, draws)?;
        self.gemma4_hold_rows(rows, draws, tokens.len())?;
        Ok(picked)
    }

    /// **Holds the rows a step answered whole for the batched head's readers**: every row read where `draws` is empty,
    /// else one a [`RowDraw::Row`], each one vocabulary wide.
    fn gemma4_hold_rows(
        &mut self,
        answered: Vec<Option<Vec<f32>>>,
        draws: &[RowDraw],
        read: usize,
    ) -> io::Result<()> {
        let vocabulary = self.vocabulary();
        let whole = if draws.is_empty() {
            read
        } else {
            draws.iter().filter(|draw| **draw == RowDraw::Row).count()
        };
        let flat: Vec<f32> = answered.into_iter().flatten().flatten().collect();
        if flat.len() != whole * vocabulary {
            return Err(io::Error::other(
                "a Gemma 4 step answered rows that are not one vocabulary a row answered whole",
            ));
        }
        let rows = flat
            .chunks_exact(vocabulary.max(1))
            .map(<[f32]>::to_vec)
            .collect();
        if let ProgramPart::Gemma4(part) = &mut self.program {
            part.pending = rows;
        }
        Ok(())
    }

    /// **[`Self::verify_rows`] for Gemma 4**: the flattened streams (a token a stream, each run's in its positions'
    /// order) read back as runs, one a seat, and stepped as one step of the program with every row's logits read; the
    /// rows wait for the batched head's readers in the streams' order, each the bits its token answers as a step of its
    /// own.
    pub(super) fn gemma4_verify(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
    ) -> io::Result<Duration> {
        let began = std::time::Instant::now();
        self.gemma4_verify_drawn(tokens, streams, &[])?;
        Ok(began.elapsed())
    }

    /// **[`Self::gemma4_verify`] with each stream's row answered as `draws` says** (one a stream; none answers every
    /// row whole), as [`Self::gemma4_decode_drawn`] answers them.
    pub(crate) fn gemma4_verify_drawn(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        draws: &[RowDraw],
    ) -> io::Result<Vec<Picked>> {
        if tokens.len() != streams.len() || tokens.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a verify pass of one token a stream",
            ));
        }
        // each run: (seat, its first stream, its tokens)
        let mut spans: Vec<(u32, usize, usize)> = Vec::new();
        for (index, stream) in streams.iter().enumerate() {
            match spans.last_mut() {
                Some((region, start, count))
                    if *region == stream.region
                        && streams[*start].position as usize + *count
                            == stream.position as usize =>
                {
                    *count += 1;
                }
                _ => spans.push((stream.region, index, 1)),
            }
        }
        // **a staged seat verifies no run** (decision 8 of ADR-0069's amendment of 2026-11-23, every engine's rule):
        // answered as the verify word's ordinary wait, which a host reads as a plain round, with nothing mapped or
        // dispatched
        if let Some(staged) = self.pool.staged_seat()
            && streams
                .iter()
                .any(|stream| stream.region as usize == staged)
        {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                crate::kernels::schedule::staged_seat_verifies_no_run(staged),
            ));
        }
        for (region, start, _) in &spans {
            self.admit_unfrozen(*region as usize, streams[*start].position as usize)?;
        }
        let runs: Vec<(Seat, &[u32], usize, RowsRead)> = spans
            .iter()
            .map(|(region, start, count)| {
                (
                    Seat::admitted(*region as usize),
                    &tokens[*start..*start + *count],
                    streams[*start].position as usize,
                    RowsRead::Every,
                )
            })
            .collect();
        let (rows, picked) = self.gemma4_step_drawn(&runs, draws)?;
        self.gemma4_hold_rows(rows, draws, tokens.len())?;
        Ok(picked)
    }

    /// **The rows the last batched decode or verify pass answered**, taken once: the batched head's readers for Gemma 4.
    pub(crate) fn gemma4_take_rows(&mut self) -> io::Result<Vec<Vec<f32>>> {
        match &mut self.program {
            ProgramPart::Gemma4(part) if !part.pending.is_empty() => {
                Ok(std::mem::take(&mut part.pending))
            }
            _ => Err(io::Error::other(
                "the batched head of a Gemma 4 program read before a batched decode answered",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BlockOffset, GEMMA4_BLOCK_OFFSET};

    /// **A ring's marks are their passes', and their drop never takes a pass's answers** (the review's Medium of the
    /// engine commit): a chained pass's marks are taken at its submit and kept with it until the chain drains, a
    /// synchronous step's before it runs; the drop after the passes' effect answers no error (a stale mark drops
    /// nothing, `SeatLanes::commit_marks`, held by its host test; any other failure is the engine's ring fault, which the
    /// next step's preparation refuses by name); a pass that did not complete commits nothing.
    ///
    /// **Mutation caught:** a mark taken at collection (it carries the generation of whatever request the seat holds
    /// then), the drop's failure propagated after the effect (`?`), a fault no step refuses, or a failed pass's marks
    /// committed.
    #[test]
    fn a_rings_marks_are_their_passes_and_their_drop_takes_no_answer() {
        let source = include_str!("gemma4_program.rs");
        let body = |name: &str| {
            source
                .split_once(name)
                .unwrap_or_else(|| panic!("{name}"))
                .1
                .split_once("\n    }\n")
                .expect("the function's end")
                .0
        };
        let submit = body("fn gemma4_chained_submit(");
        let submitted = submit
            .find("engine.chained_submit(&view, &stepped, sources, draws);")
            .expect("the submit");
        let answered = submit.find("submitted?;").expect("the submit's answer");
        assert!(submitted < answered);
        let submitted = answered;
        let marked = submit
            .find("tenta_pool_runtime::RingMarks::take(")
            .expect("the marks at submit");
        let kept = submit
            .find(".submitted(marks, ")
            .expect("kept with the pass");
        assert!(submitted < marked && marked < kept);
        let step = body("fn gemma4_step_drawn(");
        let marked = step
            .find("tenta_pool_runtime::RingMarks::take(")
            .expect("the marks before the step");
        let ran = step.find("engine.step_drawn(").expect("the step");
        let dropped = step
            .find("self.drop_after_effect(marks);")
            .expect("the drop");
        assert!(marked < ran && ran < dropped);
        // **a ring's prompt word is one piece**: a wider word is refused by name before its step
        let span = body("fn gemma4_prefill_span(");
        let refused = span
            .find("tokens.len() > self.pool.lanes.widest_word()")
            .expect("a wide word refused");
        let stepped = span.find("self.gemma4_step(").expect("the step");
        assert!(refused < stepped);
        assert!(!span.contains("tokens.chunks("));
        let complete = body("fn gemma4_complete_chained(");
        let answered = complete
            .find("part.rings.completed(completed.is_ok(), drained)")
            .expect("a failed pass's marks committed by none");
        let dropped = complete
            .find("self.drop_after_effect(marks);")
            .expect("the drop");
        assert!(answered < dropped);
        let program = source
            .split("\n#[cfg(test)]\nmod tests")
            .next()
            .expect("the program's side");
        assert!(!program.contains("drop_after_effect(marks)?"));
        assert!(!program.contains(".mark("));
        assert!(!program.contains("commit_marks("));
        assert!(!program.contains("lanes.commit(table"));
        assert_eq!(
            program
                .matches("part.rings.commit(lanes, table, marks)")
                .count(),
            1
        );
        let prepare = body("fn gemma4_prepare<'t>(");
        assert!(prepare.contains("part.rings.fault()"));
    }

    /// **A Gemma 4 step over the staged seat reads the tier through the stage window in that order**: the room road and
    /// the rows (whose staged row is written through the window, `staged_or`) first, the pass's tier runs taken after
    /// them, and the program's step handed the reads, its pool readers each naming the row it reads (a load of
    /// `kv_stage::stage_marks`). The bits against a resident run are the card test's
    /// (`dense_disk_tier_card_tests::a_gemma4_seat_past_the_card_and_the_store_steps_staged_with_the_resident_rows`).
    ///
    /// **Mutation caught:** the tier's runs taken before the rows are mapped (a stale or missing staged row), the step
    /// handed no reads, or any pool reader, not only the first of a kernel, that names no row (an ungated read of the
    /// window): a dispatch handed the pool's address by a plain push, or the key/value write or the attention pushed
    /// plainly anywhere.
    #[test]
    fn a_gemma4_step_over_the_staged_seat_reads_the_tier_after_its_rows_are_mapped() {
        let source = include_str!("gemma4_program.rs");
        let body = |name: &str| {
            source
                .split_once(name)
                .unwrap_or_else(|| panic!("{name}"))
                .1
                .split_once("\n    }\n")
                .expect("the function's end")
                .0
        };
        // the rows are made ready and mapped by the preparation, which the step asks before it takes the tier's runs
        let prepare = body("fn gemma4_prepare<'t>(");
        let ready = prepare.find("self.ready_rows(&ready)?").expect("the room");
        let mapped = prepare.find("self.lane_tables(seat,").expect("the rows");
        assert!(ready < mapped);
        // **every cut and release of a lane region is the seat's lanes'** (`SeatLanes::rewind` and `release`, ADR-0069
        // amendment of 2026-12-05): this program cuts, releases and promises no region of the table itself
        let program_side = source
            .split("\n#[cfg(test)]\nmod tests")
            .next()
            .expect("the program's side");
        for call in [
            "truncate_and_row(",
            ".truncate(",
            "table.release(",
            "table.reserve(",
            "map_and_row(",
        ] {
            assert!(
                !program_side.contains(call),
                "`{call}` cuts, releases, promises or maps a lane region past the seat's lanes"
            );
        }
        let step = body("fn gemma4_step_drawn(");
        let at = |needle: &str| step.find(needle).unwrap_or_else(|| panic!("{needle}"));
        let prepared = at("self.gemma4_prepare(runs)");
        let taken = at("KvStage::take_pass");
        let dispatched = at("engine.step_drawn(&view, &stepped, staged.as_mut(), draws)");
        assert!(prepared < taken && taken < dispatched);
        let program = include_str!("../gemma4.rs");
        // (the program's own tests are no dispatch of a step)
        // (whitespace collapsed and a method chain's breaks joined: `self.runner .push_loading(` is the push)
        let program = program
            .split("\n#[cfg(test)]\nmod ")
            .next()
            .expect("the program")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .replace(" .", ".");
        let program = program.as_str();
        let pushes = [
            "self.runner.push_loading(",
            "self.runner.push(",
            "self.push(",
        ];
        let next_push = |from: usize| {
            pushes
                .iter()
                .filter_map(|push| program[from..].find(push).map(|at| (from + at, *push)))
                .min()
                .expect("a push after the pool's address")
        };
        let call = |at: usize| program[at..].split(")?;").next().expect("the call");
        // **every dispatch that is handed the pool's address names the arena it reads**: each use of a
        // name bound from `pool.place(...)` is followed by a loading push that names the load of that place's slot
        // (the slot where the layer's lane is a full one, none for a ring's: `KvLanes::load_of_row`'s rule)
        assert!(program.contains(
            "let load = self.lanes.lanes().get(lane).is_some_and(|kind| kind.window.is_none()).then_some(slot);"
        ));
        let mut uses = 0;
        for bound in program.match_indices("= pool.place(").map(|(at, _)| at) {
            let name = program[..bound]
                .trim_end()
                .rsplit(' ')
                .next()
                .expect("the name");
            let place = program[bound..]
                .split_once("pool.place(")
                .and_then(|(_, rest)| rest.split_once(')'))
                .expect("the place")
                .0;
            let after = bound + program[bound..].find(';').expect("the binding's end");
            for (at, _) in program[after..].match_indices(name) {
                let (push_at, push) = next_push(after + at);
                assert!(
                    push.starts_with("self.runner.push_loading"),
                    "the use at byte {}",
                    after + at
                );
                // (the place's arena is its lane's slot, `pool.place(slot, place)`: the push names the slot, and the name
                // is bound once a layer, from its row's lane, so no other figure shadows it before the push)
                let arena = place.split(", ").next().expect("the slot");
                assert_eq!(
                    program.matches(&format!("let {arena} ")).count()
                        + program.matches(&format!("let mut {arena} ")).count(),
                    0,
                    "`{arena}` bound by a plain `let`: a figure shadowing the layer's slot"
                );
                assert_eq!(arena, "slot", "the place's arena is the layer's slot");
                assert!(
                    call(push_at)
                        .trim_end()
                        .trim_end_matches(',')
                        .ends_with(", load"),
                    "the loading push at byte {push_at} names the slot's load"
                );
                uses += 1;
            }
        }
        assert!(
            uses >= 2,
            "the key and value norms and the attention reach the pool"
        );
        // the pool-reading kernels are pushed by the reading push alone, every time
        // (the attention's program is the layer's shape's, chosen once at the load, a shape no program holds refused
        // there, and pushed by the reading push)
        let flat = program.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(flat.matches("Gemma4Kernel::AttentionTiled").count(), 0);
        // (and once in `gemma4_fp8_cache_runs`, the plan's question whether every layer has an FP8 program)
        assert_eq!(flat.matches("tiled_attention(TiledShape {").count(), 2);
        assert!(flat.contains(
            "let attention = layer_program(block, index, layer_query, &lane_rows).ok_or_else(|| refused(TILED_SHAPE_REFUSED))?;"
        ));
        assert!(flat.contains("(layer.kv_heads, layer.values_from_keys, layer.attention)"));
        assert_eq!(flat.matches("push_loading( attention,").count(), 1);
        assert!(flat.contains("self.runner.push_loading( attention,"));
        // (the norms that write the pool, the key's and the value's, chained with the query's in one dispatch gated
        // on the load: the head norm's, or the norm's chain)
        assert!(flat.contains(
            "let (kernel, (chain, workgroups)) = head_norms(&[keys, values, queries])?; \
             self.state_next(&chained_addresses(&[keys, values, queries]), false); \
             self.runner.push_loading(kernel, workgroups, &chain, load)?;"
        ));
        // and the runner's plain push is reached only through the program's one wrapper
        assert_eq!(program.matches("self.runner.push(").count(), 1);
    }

    /// **The programs that read and write a Gemma 4 pool address it as [`GEMMA4_BLOCK_OFFSET`] says**: every tiled
    /// attention program places its tile by 64-bit bases (no 32-bit block offset of the table's entry is left), and
    /// the norms write the pool row at a 64-bit offset; a program whose block offset is 32-bit says `Bits32`, and the
    /// pool is cut to `2^32` bytes of an arena.
    ///
    /// **Mutation caught:** the `far` tile turned off in kernel-forge (the attention before 2026-12-06), or
    /// `GEMMA4_BLOCK_OFFSET` left `Bits64` over a program that forms the offset in 32 bits.
    #[test]
    fn the_programs_address_a_pool_as_gemma4_block_offset_says() {
        let asm = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("asm");
        let read = |name: &str| {
            std::fs::read_to_string(asm.join(format!("{name}_gfx1201_v1.s")))
                .expect("the program's source")
        };
        let mut wide = true;
        for shape in [
            "sliding",
            "full",
            "sliding_kv2",
            "full_kv2",
            "sliding_q16_kv8",
            "full_q16_kv1",
            "sliding_q32_kv16",
            "sliding_q8_kv4",
            "full_q8_kv1_row1024",
            "sliding_q4_kv1",
            "full_q4_kv1",
        ]
        .map(|shape| format!("gemma4_attention_tiled_{shape}"))
        .into_iter()
        .chain(
            [
                "gemma4_attention_shared_full_q32_kv4",
                "gemma4_attention_shared_full_q16_kv2",
            ]
            .map(str::to_owned),
        ) {
            let source = read(&shape);
            let tile = source.contains("s_addc_u32 s37, s9, s39")
                && source.contains("s_addc_u32 s39, s11, s39");
            let narrow = source.contains("s_lshl_b32 s43, s43,")
                || source.lines().any(|line| {
                    let line = line.trim();
                    line.starts_with("global_load")
                        && (line.contains("s[8:9]") || line.contains("s[10:11]"))
                });
            assert!(tile != narrow, "{shape}: one way of placing a tile");
            wide &= tile;
        }
        for norm in ["gemma4_norm", "gemma4_norm_wide", "gemma4_head_norm"] {
            let source = read(norm);
            wide &= source.contains("s_mul_hi_u32 s57, s51, s46")
                && source.contains("s_addc_u32 s57, s45, s57");
        }
        assert_eq!(
            GEMMA4_BLOCK_OFFSET,
            if wide {
                BlockOffset::Bits64
            } else {
                BlockOffset::Bits32
            }
        );
    }
}
