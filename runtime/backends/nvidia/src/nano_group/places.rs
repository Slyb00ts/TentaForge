// =============================================================================
// File: places.rs
// Description: Where a card of a Nano tensor group keeps its share of the model and the work of a pass.
// Example: let work = Work::new(form, ranks, window, prompt)?; let place = base + work.streams as u64;
// =============================================================================

use crate::emitter::kernels::nano_chain::jobs::Steps;
use crate::emitter::kernels::nano_chain::{
    ANSWER, CACHE_ROW, CHOICE, CHUNK, CUTS, FLAG, GROUP, HEAD, LAYER_BLOCK, LINE, MOST_ROWS,
    PICK_ROW, PICKS, READ, RECORD, ROW, RUN, ReadPlaces, RowForm, SEEN, SLICES, STREAMS, TILE,
    TileKind,
};
use crate::engine::EngineError;
use std::ops::Range;
use tenta_core_types::ModelShape;
use tenta_tensor_parallel::nemochonk::group::SUM_PARTS;
pub(super) use tenta_tensor_parallel::nemochonk::group::{LATENT, QUERY_HEADS, WIDTH};
/// The heads of the recurrence, and the hidden units of an expert or a shared pair.
pub(super) use tenta_tensor_parallel::nemochonk::pass::{
    PASS_HEADS as HEADS, PASS_UNITS as HIDDEN,
};

pub(super) const LAYERS: usize = ModelShape::nemochonk_nano().layers;
pub(super) const VOCABULARY: usize = 262_144;
pub(super) const EXPERTS: usize = 512;
/// The hidden units of a dense pair.
pub(super) const DENSE: usize = 12_288;
/// The channels of a head of the recurrence, and those of a sparse layer's.
pub(super) const VALUE: usize = 64;
pub(super) const KEY: usize = 128;
pub(super) const CHANNELS: usize = 256;
/// The sparse layers, and the bytes that a card keeps of a block of the cache over all of them.
pub(super) const SPARSE: usize = 8;
const _: () = assert!(LAYERS == 32 + SPARSE && SPARSE == CUTS);
pub(crate) const BLOCK: usize = SPARSE * LAYER_BLOCK;
/// The rows whose sums a card keeps for the host, those of all passes of a call.
pub(super) const KEPT_ROWS: usize = 128;
/// The positions that a row attends to, all that it sees or its choice of them, and the runs that all of them may be in one slice.
pub(super) const ATTENDED: usize = SEEN;
pub(super) const RUNS: usize = ATTENDED / CHUNK;
/// The numbers of a row's queries for that choice.
pub(super) const ASKED: usize = 512;
/// The pieces of a product over the streams' columns: a job of all of them would wait for one read after another.
pub(super) use crate::emitter::kernels::nano_chain::PIECES;
/// The rows of a job of a product.
pub(super) const JOB_ROWS: usize = 32;

/// A matrix, or a part of its rows and columns, as a card holds it: tiles of 16 rows and 32 columns. Those of a part lie among
/// the others of the matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Matrix {
    pub at: u64,
    pub rows: usize,
    pub tiles: usize,
    pub kind: TileKind,
    /// The bytes from the tiles of 16 rows to the next ones.
    pub unit: usize,
}

impl Matrix {
    /// A whole matrix at an address.
    pub const fn new(at: u64, [rows, tiles]: [usize; 2], kind: TileKind) -> Self {
        Self {
            at,
            rows,
            tiles,
            kind,
            unit: tiles * kind.bytes(),
        }
    }

    /// The part of these rows and columns, whole tiles of both.
    pub fn part(&self, rows: Range<usize>, columns: Range<usize>) -> Self {
        let at = rows.start / 16 * self.unit + columns.start / TILE * self.tile();
        Self {
            at: self.at + at as u64,
            rows: rows.len(),
            tiles: columns.len() / TILE,
            ..*self
        }
    }

    /// The bytes of a tile.
    pub const fn tile(&self) -> usize {
        self.kind.bytes()
    }

    #[cfg(test)]
    pub const fn bytes(&self) -> usize {
        self.rows / 16 * self.unit
    }

    /// The address of a tile of a job's first row.
    pub const fn job(&self, job: usize, tile: usize) -> u64 {
        self.at + (job * JOB_ROWS / 16 * self.unit + tile * self.tile()) as u64
    }

    pub const fn jobs(&self) -> usize {
        self.rows / JOB_ROWS
    }
}

/// The rows of a pass in their form for the products, by group of rows, and behind them the scales of codes.
#[derive(Clone, Copy, Debug)]
pub(super) struct Codes {
    pub form: RowForm,
    pub at: usize,
    pub tiles: usize,
}

impl Codes {
    const GROUPS: usize = MOST_ROWS / GROUP;

    const fn bytes(form: RowForm, tiles: usize) -> usize {
        Self::GROUPS * tiles * (form.tile() + form.scales())
    }

    pub const fn steps(&self) -> Steps {
        Steps {
            codes: self.tiles * self.form.tile(),
            scales: self.tiles * self.form.scales(),
        }
    }

    /// Where the codes of a tile and their scales lie, those of the first row of the first group.
    pub const fn tile(&self, tile: usize) -> [usize; 2] {
        [
            self.at + tile * self.form.tile(),
            self.at + Self::GROUPS * self.tiles * self.form.tile() + tile * self.form.scales(),
        ]
    }

    /// [`Self::tile`] for one row of the pass.
    pub const fn row(&self, tile: usize, row: usize) -> [usize; 2] {
        let [codes, scales] = self.tile(tile);
        let steps = self.steps();
        [
            codes + row / GROUP * steps.codes + row % GROUP * self.form.cell(),
            scales + row / GROUP * steps.scales + row % GROUP * 4,
        ]
    }
}

/// Where the parts of a sum lie: each a flag, then rows of numbers.
#[derive(Clone, Copy, Debug)]
pub(super) struct Slot {
    pub at: usize,
    pub columns: usize,
}

impl Slot {
    /// The bytes from one part to the next.
    pub const fn apart(&self) -> usize {
        (FLAG + MOST_ROWS * self.columns * 4).next_multiple_of(256)
    }

    pub const fn bytes(&self) -> usize {
        SUM_PARTS * self.apart()
    }

    /// A part, which begins with its flag.
    pub const fn part(&self, part: usize) -> usize {
        self.at + part * self.apart()
    }

    /// The numbers of a row of a part.
    pub const fn row(&self, part: usize, row: usize) -> usize {
        self.part(part) + FLAG + row * self.columns * 4
    }
}

/// Where the scores of the rows lie that choose their positions: those of a slice in so many [`LINE`]s, where a row has the ones that it
/// needs behind the rows before it. The flags of the slices lie for themselves, because a prompt writes over all scores.
#[derive(Clone, Copy, Debug)]
pub(super) struct Scores {
    flags: usize,
    at: usize,
    /// The lines of a slice, and how many rows of the longest have theirs there.
    pub lines: usize,
    pub rows: usize,
}

impl Scores {
    /// The bytes from one slice to the next.
    pub const fn apart(&self) -> usize {
        self.lines * LINE
    }

    /// The first score of a slice, and its flag.
    pub const fn slice(&self, slice: usize) -> [usize; 2] {
        [self.at + slice * self.apart(), self.flags + slice * FLAG]
    }
}

/// The [`LINE`]s that the scores of a row which sees so many positions take of every slice, none where it attends to all of them.
pub(super) const fn score_lines(visible: usize) -> usize {
    if visible > SEEN {
        visible.div_ceil(SLICES * LINE / 4)
    } else {
        0
    }
}

/// The room that the scores of a card's rows share, those of a pass and those of a launch of a prompt, for the two never run at
/// once: sixteen million positions, or what one row sees where that is more. Rows that do not fit in it take turns. A launch of a
/// prompt has a row for every multiprocessor of an RTX 3090 in it as deep as 200,000 positions, and less room leaves some idle there.
pub(crate) const SCORE_ROOM: usize = 64 << 20;

/// The work of a pass in a card's buffer, by offset. A place is used again in every layer: what fills it anew waits for
/// everybody who reads it, by way of the exchange between them.
#[derive(Clone, Copy, Debug)]
pub(super) struct Work {
    /// How the rows lie for the products.
    pub form: RowForm,
    /// What the host writes before a pass.
    pub header: usize,
    pub embeddings: usize,
    /// What it reads behind one: the word of a lost pass, then the answer of every row.
    pub lost: usize,
    pub best: usize,
    pub counters: usize,
    pub peers: usize,
    pub streams: usize,
    /// The two reads of a turn, [`ReadPlaces`] each.
    pub reads: usize,
    /// The products in front of a mixer, a pair's, the latent row's, each by piece and row.
    pub mixer: usize,
    pub pair: usize,
    pub down: usize,
    pub mixed: Codes,
    pub hidden: Codes,
    pub latent: Codes,
    pub routed: Codes,
    pub up: usize,
    pub scores: usize,
    pub picks: usize,
    /// The hidden units of a row's experts, [`PICKS`] sets of codes, and their answers by part, row and pick.
    pub units: [usize; PICKS],
    pub unit_tiles: usize,
    pub answers: usize,
    pub records: usize,
    /// The records of the slices for each card's heads, [`Slot`] behind slot: a part has a line a row and head, then one of the heads'
    /// maxima and masses.
    pub slices: Slot,
    /// For the choice of a row that sees more: its input, its queries by piece and row, what the jobs know of it and its scores by
    /// slice.
    pub asked: Codes,
    pub queries: usize,
    pub choices: usize,
    pub seen: Scores,
    /// What rows of the prediction head read, both sides, and the products of it by piece and row. Its sums over the vocabulary
    /// leave those of the model's last pass alone.
    pub joined: Codes,
    pub projected: usize,
    pub drafted: usize,
    pub logits: usize,
    /// The sums of [`KEPT_ROWS`] rows.
    pub kept: usize,
    pub candidates: usize,
    /// The slots of the sums that go to the streams and of those of the experts, two each in turn.
    pub sums: [Slot; 2],
    pub latents: [Slot; 2],
    /// What the attention of a prompt has for itself, whose scores begin behind it, where [`Self::seen`] does.
    pub prompt: usize,
    pub bytes: usize,
}

/// The counters of a pass at most.
pub(super) const COUNTERS: usize = 4096;
/// The bytes of a pass's header: the runs, then the rows.
pub(super) const HEADER: usize = MOST_ROWS * (RUN + ROW);

impl Work {
    /// The work of passes whose seats have at most `window` positions, with that of a prompt's attention: what it has for itself, and
    /// its room for scores.
    pub fn new(
        form: RowForm,
        ranks: usize,
        window: usize,
        prompt: [usize; 2],
    ) -> Result<Self, EngineError> {
        if ranks == 0 || !SUM_PARTS.is_multiple_of(ranks) {
            return Err("a Nano group has one, two or four ranks".into());
        }
        let mut end = 0_usize;
        let mut take = |bytes: usize| {
            let at = end;
            end = (at + bytes).next_multiple_of(256);
            at
        };
        let codes = |take: &mut dyn FnMut(usize) -> usize, tiles: usize| Codes {
            form,
            at: take(Codes::bytes(form, tiles)),
            tiles,
        };
        let parts = SUM_PARTS / ranks;
        let row = |columns: usize| MOST_ROWS * 4 * columns;
        let most = mixer_columns(ranks).max(sparse_columns(1));
        let unit_tiles = HIDDEN / ranks / TILE;
        // the lines of a slice: those of the longest rows, as many as fit, and at least one row's
        let longest = score_lines(window);
        let room = SCORE_ROOM.max(prompt[1]) / (SLICES * LINE);
        let lines = (MOST_ROWS * longest).min(room).max(longest);
        let slot = |take: &mut dyn FnMut(usize) -> usize, columns: usize| {
            let mut slot = Slot { at: 0, columns };
            slot.at = take(slot.bytes());
            slot
        };
        Ok(Self {
            form,
            header: take(HEADER),
            embeddings: take(row(WIDTH)),
            lost: take(4),
            best: take(ANSWER * MOST_ROWS),
            counters: take(4 * COUNTERS),
            peers: take(8 * SUM_PARTS),
            streams: take(MOST_ROWS * STREAMS),
            reads: take(2 * ReadPlaces::of(form).bytes),
            mixer: take(PIECES * row(most)),
            pair: take(PIECES * row(DENSE / ranks)),
            down: take(PIECES * row(LATENT)),
            mixed: codes(&mut take, QUERY_HEADS * CHANNELS / ranks / TILE),
            hidden: codes(&mut take, DENSE / ranks / TILE),
            latent: codes(&mut take, LATENT / TILE),
            routed: codes(&mut take, LATENT / TILE),
            up: take(row(WIDTH)),
            scores: take(row(EXPERTS)),
            picks: take(MOST_ROWS * PICK_ROW),
            units: std::array::from_fn(|_| take(Codes::bytes(form, unit_tiles))),
            unit_tiles,
            answers: take(parts * PICKS * row(LATENT)),
            records: take(MOST_ROWS * QUERY_HEADS * (SLICES / ranks) * RUNS * RECORD),
            slices: {
                let columns = slice_lines(ranks) * LINE / 4;
                let slot = Slot { at: 0, columns };
                let at = take(ranks * slot.bytes());
                Slot { at, ..slot }
            },
            asked: codes(&mut take, WIDTH / TILE),
            queries: take(PIECES * row(ASKED)),
            choices: take(MOST_ROWS * CHOICE),
            joined: codes(&mut take, 2 * WIDTH / TILE),
            projected: take(PIECES * row(WIDTH)),
            drafted: take(row(VOCABULARY / ranks)),
            logits: take(row(VOCABULARY / ranks)),
            kept: take(KEPT_ROWS * 4 * VOCABULARY / ranks),
            candidates: take(MOST_ROWS * candidates(ranks) * 8),
            sums: std::array::from_fn(|_| slot(&mut take, WIDTH)),
            latents: std::array::from_fn(|_| slot(&mut take, LATENT)),
            seen: {
                let flags = take(SLICES * FLAG);
                Scores {
                    flags,
                    at: (flags + SLICES * FLAG).next_multiple_of(256) + prompt[0],
                    lines,
                    rows: lines
                        .checked_div(longest)
                        .map_or(MOST_ROWS, |n| n.min(MOST_ROWS)),
                }
            },
            prompt: take(prompt[0] + prompt[1].max(SLICES * lines * LINE)),
            bytes: end,
        })
    }

    /// The passes of rows that see so many positions each, in their order: every pass has room for the scores of its rows.
    pub fn passes(&self, sees: impl IntoIterator<Item = usize>) -> Vec<Range<usize>> {
        let mut passes: Vec<Range<usize>> = Vec::new();
        let mut lines = 0;
        for (row, visible) in sees.into_iter().enumerate() {
            let own = score_lines(visible);
            match passes.last_mut() {
                Some(last) if last.len() < MOST_ROWS && lines + own <= self.seen.lines => {
                    last.end += 1;
                    lines += own;
                }
                _ => {
                    passes.push(row..row + 1);
                    lines = own;
                }
            }
        }
        passes
    }

    /// The most passes that so many rows of seats of their own take.
    pub const fn most_passes(&self, rows: usize) -> usize {
        rows.div_ceil(self.seen.rows)
    }

    pub const fn units(&self, pick: usize) -> Codes {
        Codes {
            form: self.form,
            at: self.units[pick],
            tiles: self.unit_tiles,
        }
    }
}

/// The words of a row that the output matrix's jobs offer: one of every sixteen.
pub(super) const fn candidates(ranks: usize) -> usize {
    VOCABULARY / ranks / 16
}

/// The lines of a row in a slice's part for one card: a head's values each, then the maxima and the masses.
pub(super) const fn slice_lines(ranks: usize) -> usize {
    QUERY_HEADS / ranks + 1
}

/// The numbers of a row's products in front of the recurrence.
pub(super) const fn mixer_columns(ranks: usize) -> usize {
    HEADS / ranks * (4 * KEY + 4 * VALUE) + 4 * HEADS
}

/// The numbers of a row's products in front of a sparse layer whose cache so many cards have whole: one is a cache that the cards
/// divide, to which each attends with every head.
pub(super) const fn sparse_columns(whole: usize) -> usize {
    CACHE_ROW + QUERY_HEADS / whole * CHANNELS
}

/// The constants of a turn: the writer's weights and gains, then those of two reads.
pub(super) const TURN: usize = 64 + 2 * READ;

/// A card's share of a layer.
#[derive(Clone, Debug)]
pub(super) struct Layer {
    pub mixer: Mixer,
    pub feed: Option<Feed>,
    /// The constants of the turns behind the mixer and behind the feed-forward pair.
    pub turns: [u64; 2],
}

#[derive(Clone, Debug)]
pub(super) enum Mixer {
    /// The recurrence: its query, keys, values, gate and rates, the parts of its output, the constants of the card's heads and
    /// its place in a seat's record.
    Heads {
        inputs: [Matrix; 5],
        output: Vec<Matrix>,
        constants: u64,
        record: usize,
    },
    /// A sparse layer: its key, value and selection key, its query, the parts of its output, the norm of the selection key,
    /// the queries of the selection with the constants of their input, and its number among its kind.
    Sparse {
        inputs: [Matrix; 4],
        output: Vec<Matrix>,
        norm: u64,
        queries: Matrix,
        asks: u64,
        number: usize,
    },
}

#[derive(Clone, Debug)]
pub(super) struct Feed {
    pub up: Matrix,
    pub down: Vec<Matrix>,
    pub routed: Option<Routed>,
}

#[derive(Clone, Debug)]
pub(super) struct Routed {
    pub router: u64,
    pub biases: u64,
    pub down: Matrix,
    pub up: Matrix,
    pub gains: u64,
    /// Every expert's hidden units one expert behind another, and the parts of their answers.
    pub units: Matrix,
    pub answers: Vec<Matrix>,
}

/// A card's share of the model.
#[derive(Clone, Debug)]
pub(super) struct Share {
    pub ranks: usize,
    pub rank: usize,
    pub layers: Vec<Layer>,
    /// The constants of the turn that begins a pass.
    pub first: u64,
    pub output: Matrix,
}

impl Share {
    /// The form that the rows have for the matrices, by the output's. A load lays no matrix that this form does not meet.
    pub const fn form(&self) -> RowForm {
        match self.output.kind {
            TileKind::Q8 | TileKind::Fp4 => RowForm::Codes,
            TileKind::Bf16 => RowForm::Numbers,
        }
    }
}

/// What stands in front of the prediction head's layer: the gains of the embedding and of the readout, and the matrix that takes
/// both to the streams' width.
#[derive(Clone, Copy, Debug)]
pub(super) struct Join {
    pub gains: [u64; 2],
    pub matrix: Matrix,
}

/// The bytes of a seat's record on a card of so many heads.
pub(super) const fn record_bytes(heads: usize) -> usize {
    (LAYERS - SPARSE) * heads * HEAD
}
