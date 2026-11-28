// =============================================================================
// File: dense_shares.rs
// Description: The dense engine's share programs (ADR-0049 slice S24-7b) run on the card beside
//              the whole model's programs over the same rows: every share of Bielik's eight key
//              heads a floor partition over two to eight cards gives, its appended cache, its
//              prompt, fused decode and verify-row attention and its rotation, each answer
//              returned with the whole programs' answer for the same heads to be compared bit for
//              bit.
// Example: let answers = dense_share_answers(&mut runner, 37, 48, CacheStreams::HALF)?;
// =============================================================================

//! **What this is for.** A card of a dense tensor-parallel group attends its share of the key
//! heads alone through programs emitted for the share's count (`AttentionFlashH4` .. `H16`,
//! `AttentionDecodeFusedH4` .. `H16`, `AttentionDecodeRowsH4` .. `H16`, the appends of rows of 128,
//! 256, 384 and 512 and `RotaryBatchedHeads`). Each must answer, for its heads, exactly what the
//! thirty-two-head program answers for the same heads over the same cache: the programs are the
//! whole program's body emitted at another geometry, and this is what holds them to it on the card.
//! The same holds over the dense engine's FP8 cache (ADR-0050 amendment of 2026-11-27): a share's
//! four FP8 programs against the whole model's four, the appended codes and scales byte for byte
//! and every attended row bit for bit.
//!
//! **A share's decoding row is the whole program's bits below 8,192 positions only.** A decoding
//! row is cut into slices by its reach and by the heads its program answers
//! (`chunk::attention_slices`): a share takes an eighth slice from 8,192 positions and the whole
//! model never does, so past that reach a share's partial sums meet in another order (ADR-0049
//! amendment of 2026-11-28). The comparison here runs below it; [`dense_spread_answers`] holds each
//! program to itself at every reach.
//!
//! The rows are random — keys, values and queries, and rotary coefficients that are random rather
//! than a model's, since a rotation is the same arithmetic whatever its angle — and the block table
//! runs backwards, so a program that computed where a block ought to be rather than reading where
//! it is answers from another position. Nothing here is a model, and nothing here is a gate result.
//! `examples/qwen38-ops.rs` runs it and compares every answer.

use std::io;

use super::catalogue::{CacheRow, CacheStreams};
use super::chunk::{
    AttentionRoad, AttentionSpread, BatchStream, DENSE_GROUP, DENSE_HEAD_DIM,
    DecodeAttentionAddresses, DenseHeads, KV_BLOCK_POSITIONS, KV_ELEMENTS, RowVa,
    attention_decode_split, attention_slices, attention_split_scratch_bytes, decode_attention_plan,
};
use super::gemm::half_value;
use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, kv_append_arguments};
use crate::memory::MemoryBuffer;

/// The whole model's key heads, query heads and their rows.
const KEY_HEADS: usize = KV_ELEMENTS / DENSE_HEAD_DIM;
const HEADS: usize = KEY_HEADS * DENSE_GROUP;
const ROW: usize = KV_ELEMENTS;
const QUERY_ROW: usize = HEADS * DENSE_HEAD_DIM;
/// Rows of the verify pass: a run of a seat's consecutive positions.
const VERIFY_ROWS: usize = 3;

/// **One share program's answer beside the whole program's answer for the same heads.**
pub struct ShareAnswer {
    /// The share's program.
    pub program: Program,
    /// What was compared, for the report.
    pub name: String,
    pub answered: Vec<f32>,
    pub whole: Vec<f32>,
}

/// A small deterministic generator, so a run is reproducible.
fn unit(seed: u64, index: usize) -> f32 {
    let mut state = seed ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    state ^= state >> 30;
    state = state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    state ^= state >> 27;
    state = state.wrapping_mul(0x94d0_49bb_1331_11eb);
    state ^= state >> 31;
    ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
}

fn upload(runner: &DispatchRunner, values: &[f32]) -> io::Result<MemoryBuffer> {
    let mut buffer = runner.allocate((values.len() * 4).max(4) as u64)?;
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    buffer.write(0, &bytes)?;
    Ok(buffer)
}

fn read_floats(buffer: &MemoryBuffer, count: usize) -> io::Result<Vec<f32>> {
    let mut bytes = vec![0u8; count * 4];
    buffer.read(0, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

/// A cache buffer's cells, `cells` halves widened exactly.
fn read_halves(buffer: &MemoryBuffer, cells: usize) -> io::Result<Vec<f32>> {
    let mut bytes = vec![0u8; cells * 2];
    buffer.read(0, &mut bytes)?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| half_value(u16::from_le_bytes(*pair)))
        .collect())
}

/// **What one stream's pool holds**: an element a cell, a row of the card's key heads a position
/// (a half widened exactly, or an E4M3 code as its byte's value), and for the FP8 key stream the
/// scales that follow each block's codes, a key head's sixteen side by side.
struct Cells {
    rows: Vec<f32>,
    scales: Vec<f32>,
}

impl Cells {
    /// `heads`'s part of a pool of the whole model's row: its columns of every position and its
    /// key heads' scales of every block.
    fn of_heads(&self, heads: DenseHeads) -> Vec<f32> {
        let mut cells = columns(
            &self.rows,
            ROW,
            heads.first_key * DENSE_HEAD_DIM,
            heads.kv_elements(),
        );
        cells.extend(columns(
            &self.scales,
            KEY_HEADS * KV_BLOCK_POSITIONS,
            heads.first_key * KV_BLOCK_POSITIONS,
            heads.key_heads * KV_BLOCK_POSITIONS,
        ));
        cells
    }

    /// Every cell, rows then scales: a share's own pool in the order [`Self::of_heads`] answers.
    fn all(&self) -> Vec<f32> {
        [self.rows.as_slice(), self.scales.as_slice()].concat()
    }
}

/// The columns `[start, start + width)` of every row of `stride`.
fn columns(source: &[f32], stride: usize, start: usize, width: usize) -> Vec<f32> {
    source
        .chunks(stride)
        .flat_map(|line| line[start..start + width].iter().copied())
        .collect()
}

/// **The geometry of one comparison**: a history of `first` positions, a prompt chunk of `chunk`
/// after it, and decode rows after the chunk.
struct Bench {
    first: usize,
    chunk: usize,
    blocks: usize,
    table: MemoryBuffer,
    keys: Vec<f32>,
    values: Vec<f32>,
    queries: Vec<f32>,
    decode_queries: Vec<f32>,
    cosine: MemoryBuffer,
    sine: MemoryBuffer,
    /// The cache every pool of this comparison is written and read as.
    streams: CacheStreams,
}

impl Bench {
    /// Random rows for a history of `first` positions, a chunk of `chunk` and the decode rows
    /// after it, over a block table that runs backwards.
    fn new(
        runner: &mut DispatchRunner,
        first: usize,
        chunk: usize,
        streams: CacheStreams,
    ) -> io::Result<Self> {
        let depth = first + chunk;
        let reach = depth + VERIFY_ROWS;
        let blocks = reach.div_ceil(KV_BLOCK_POSITIONS) + 2;
        // **The table runs backwards**, so a program that computed a block's place rather than reading
        // it would read another position's cells
        let mut table = runner.allocate((blocks * 4) as u64)?;
        let entries: Vec<u8> = (0..blocks)
            .flat_map(|block| ((blocks - 1 - block) as u32).to_le_bytes())
            .collect();
        table.write(0, &entries)?;
        let positions = blocks * KV_BLOCK_POSITIONS;
        Ok(Bench {
            first,
            chunk,
            blocks,
            table,
            keys: (0..reach * ROW)
                .map(|index| unit(0x5b1, index) * 0.4)
                .collect(),
            values: (0..reach * ROW).map(|index| unit(0x5b2, index)).collect(),
            queries: (0..chunk * QUERY_ROW)
                .map(|index| unit(0x5b3, index) * 0.4)
                .collect(),
            decode_queries: (0..VERIFY_ROWS * QUERY_ROW)
                .map(|index| unit(0x5b4, index) * 0.4)
                .collect(),
            cosine: upload(
                runner,
                &(0..positions * 64)
                    .map(|index| unit(0x5b5, index))
                    .collect::<Vec<f32>>(),
            )?,
            sine: upload(
                runner,
                &(0..positions * 64)
                    .map(|index| unit(0x5b6, index))
                    .collect::<Vec<f32>>(),
            )?,
            streams,
        })
    }

    fn depth(&self) -> usize {
        self.first + self.chunk
    }

    /// `heads`'s columns of the key or value rows.
    fn kv_of(&self, rows: &[f32], heads: DenseHeads) -> Vec<f32> {
        columns(
            rows,
            ROW,
            heads.first_key * DENSE_HEAD_DIM,
            heads.kv_elements(),
        )
    }

    /// `heads`'s columns of query rows.
    fn queries_of(rows: &[f32], heads: DenseHeads) -> Vec<f32> {
        columns(
            rows,
            QUERY_ROW,
            heads.first_query() * DENSE_HEAD_DIM,
            heads.query_width(),
        )
    }

    /// **A zeroed pool of `heads`'s row with `through` positions appended**: the history in one
    /// pass, then the chunk in another, through the append `heads`' cache is written by.
    fn cache(
        &self,
        runner: &mut DispatchRunner,
        heads: DenseHeads,
        through: usize,
    ) -> io::Result<(MemoryBuffer, MemoryBuffer)> {
        let append = heads.programs_over(self.streams)?.append;
        let row = heads.kv_elements();
        let cells = self.blocks * KV_BLOCK_POSITIONS * row;
        let (key_row, value_row) = self.streams.dense_rows();
        let key_cache = runner.allocate_device(key_row.bytes(cells) as u64)?;
        let value_cache = runner.allocate_device(value_row.bytes(cells) as u64)?;
        let key_source = upload(runner, &self.kv_of(&self.keys, heads))?;
        let value_source = upload(runner, &self.kv_of(&self.values, heads))?;
        // (a history of no position is no pass)
        let mut passes = Vec::new();
        if self.first > 0 {
            passes.push((0usize, self.first));
        }
        if through > self.first {
            passes.push((self.first, through - self.first));
        }
        for (at, count) in passes {
            runner.submit(&[Dispatch {
                program: append,
                barrier: true,
                workgroups: if self.streams.fp8_keys {
                    heads.fp8_append_workgroups(count)
                } else {
                    count * row / usize::from(append.threads())
                } as u32,
                arguments: kv_append_arguments(
                    key_cache.va(),
                    value_cache.va(),
                    key_source.va() + (at * row * 4) as u64,
                    value_source.va() + (at * row * 4) as u64,
                    at,
                    0,
                    RowVa::flat(self.table.va()),
                ),
            }])?;
        }
        Ok((key_cache, value_cache))
    }

    /// Every cell of stream `stream` (0 the keys, 1 the values) of a pool of `heads`'s row.
    fn cells(&self, heads: DenseHeads, cache: &MemoryBuffer, stream: usize) -> io::Result<Cells> {
        let row = heads.kv_elements();
        let (key_row, value_row) = self.streams.dense_rows();
        let kind = if stream == 0 { key_row } else { value_row };
        if kind == CacheRow::Half {
            return Ok(Cells {
                rows: read_halves(cache, self.blocks * KV_BLOCK_POSITIONS * row)?,
                scales: Vec::new(),
            });
        }
        let block = kind.bytes(KV_BLOCK_POSITIONS * row);
        let codes = KV_BLOCK_POSITIONS * row;
        let mut bytes = vec![0u8; self.blocks * block];
        cache.read(0, &mut bytes)?;
        let (mut rows, mut scales) = (Vec::new(), Vec::new());
        for block in bytes.chunks(block) {
            rows.extend(block[..codes].iter().map(|code| f32::from(*code)));
            scales.extend(
                block[codes..]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word)),
            );
        }
        Ok(Cells { rows, scales })
    }

    /// **The chunk's prompt attention over `heads`** through their prompt program.
    fn prompt(
        &self,
        runner: &mut DispatchRunner,
        heads: DenseHeads,
        cache: &(MemoryBuffer, MemoryBuffer),
    ) -> io::Result<Vec<f32>> {
        let program = heads.programs_over(self.streams)?.prompt;
        let query = upload(runner, &Self::queries_of(&self.queries, heads))?;
        let out = runner.allocate((self.chunk * heads.query_width() * 4) as u64)?;
        runner.submit(&[Dispatch {
            program,
            barrier: true,
            workgroups: (self.chunk / 16 * heads.query_heads()) as u32,
            arguments: vec![
                (0, out.va()),
                (8, query.va()),
                (16, cache.0.va()),
                (24, cache.1.va()),
                (48, self.first as u64),
                (52, 0),
                RowVa::flat(self.table.va()).argument(56),
            ],
        }])?;
        read_floats(&out, self.chunk * heads.query_width())
    }

    /// **The chunk's rows of `width` elements turned in place**, by `RotaryBatched` (a power of two
    /// of pairs a token, `heads` `None`) or `RotaryBatchedHeads` over `heads` heads a token.
    fn rotate(
        &self,
        runner: &mut DispatchRunner,
        rows: &[f32],
        width: usize,
        heads: Option<usize>,
    ) -> io::Result<Vec<f32>> {
        let buffer = upload(runner, rows)?;
        let pairs = width / 2;
        let table = (self.first * 64 * 4) as u64;
        let (program, word) = match heads {
            Some(heads) => (Program::RotaryBatchedHeads, heads as u64),
            None => (Program::RotaryBatched, u64::from(pairs.trailing_zeros())),
        };
        runner.submit(&[Dispatch {
            program,
            barrier: true,
            workgroups: (self.chunk * pairs / 256) as u32,
            arguments: vec![
                (0, buffer.va()),
                (8, buffer.va()),
                (16, self.cosine.va() + table),
                (24, self.sine.va() + table),
                (32, word),
            ],
        }])?;
        read_floats(&buffer, self.chunk * width)
    }

    /// **A decode attention over `heads`**: a plain step of one row at the chunk's end (`verify`
    /// false, the fused program), or a verify pass of [`VERIFY_ROWS`] consecutive rows of the one
    /// seat (the append-only pass, then the multi-row program). Answers the attended rows and the
    /// cache it appended to.
    fn decode(
        &self,
        runner: &mut DispatchRunner,
        heads: DenseHeads,
        verify: bool,
    ) -> io::Result<(Vec<f32>, Cells, Cells)> {
        let road = if verify {
            AttentionRoad::Rows
        } else {
            AttentionRoad::Fused
        };
        self.decode_by(runner, heads, verify, road, AttentionSpread::ByThePass)
    }

    /// The same by a stated road, its slices spread over `spread` workgroups.
    fn decode_by(
        &self,
        runner: &mut DispatchRunner,
        heads: DenseHeads,
        verify: bool,
        road: AttentionRoad,
        spread: AttentionSpread,
    ) -> io::Result<(Vec<f32>, Cells, Cells)> {
        let depth = self.depth();
        let rows = if verify { VERIFY_ROWS } else { 1 };
        let cache = self.cache(runner, heads, depth)?;
        let query = upload(
            runner,
            &Self::queries_of(&self.decode_queries[..rows * QUERY_ROW], heads),
        )?;
        let key_stage = upload(
            runner,
            &self.kv_of(&self.keys[depth * ROW..(depth + rows) * ROW], heads),
        )?;
        let value_stage = upload(
            runner,
            &self.kv_of(&self.values[depth * ROW..(depth + rows) * ROW], heads),
        )?;
        let out = runner.allocate((rows * heads.query_width() * 4) as u64)?;
        let scratch = runner.allocate_device(
            attention_split_scratch_bytes(heads.query_heads()) * VERIFY_ROWS as u64,
        )?;
        let streams: Vec<BatchStream> = (0..rows)
            .map(|row| BatchStream::in_seat(super::chunk::Seat::admitted(0), (depth + row) as u32))
            .collect::<io::Result<_>>()?;
        let mut record = Vec::with_capacity(rows * 16);
        for stream in &streams {
            record.extend_from_slice(&stream.position.to_le_bytes());
            record.extend_from_slice(&stream.region.to_le_bytes());
            record.extend_from_slice(&self.table.va().to_le_bytes());
        }
        let mut positions = runner.allocate((rows * 16) as u64)?;
        positions.write(0, &record)?;
        let plan = decode_attention_plan(
            &streams,
            verify,
            road,
            |reach| attention_slices(reach, attention_decode_split(heads.query_heads())),
            &DecodeAttentionAddresses {
                attention: out.va(),
                query: query.va(),
                keys: cache.0.va(),
                values: cache.1.va(),
                key_stage: key_stage.va(),
                value_stage: value_stage.va(),
                scratch: scratch.va(),
                positions: positions.va(),
                cosine: self.cosine.va(),
                sine: self.sine.va(),
                heads,
                cache: self.streams,
                spread,
            },
        )?;
        runner.submit(&plan)?;
        Ok((
            read_floats(&out, rows * heads.query_width())?,
            self.cells(heads, &cache.0, 0)?,
            self.cells(heads, &cache.1, 1)?,
        ))
    }
}

/// **The shares a floor partition of the eight key heads over two to eight cards gives**, each
/// once, in the order they first appear.
fn shares() -> io::Result<Vec<DenseHeads>> {
    let mut all: Vec<DenseHeads> = Vec::new();
    for ranks in 2..=KEY_HEADS {
        for share in tenta_tensor_parallel::partition::key_head_shares(HEADS, KEY_HEADS, ranks)
            .map_err(|error| io::Error::other(error.to_string()))?
        {
            let heads = DenseHeads::of_share(&share);
            if !all.contains(&heads) {
                all.push(heads);
            }
        }
    }
    Ok(all)
}

/// **Every share program's answers beside the whole programs'** over a history of `first`
/// positions and a prompt chunk of `chunk` (a multiple of sixteen, the dense prompt attention's
/// tile): for every share of the eight key heads, its appended cache, its prompt attention, the
/// rotation of its query and key rows by the heads program, and a plain decode step's and a verify
/// pass's attended rows and caches, every pool written and read as `streams` (half precision, or
/// the dense engine's FP8 cache, whose cells are its codes and its key scales). Answers one entry a
/// comparison.
///
/// # Errors
///
/// A chunk that is no multiple of sixteen, or what the card refuses.
pub fn dense_share_answers(
    runner: &mut DispatchRunner,
    first: usize,
    chunk: usize,
    streams: CacheStreams,
) -> io::Result<Vec<ShareAnswer>> {
    if chunk == 0 || !chunk.is_multiple_of(16) || chunk > 256 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the dense prompt attention takes a chunk of whole tiles of sixteen, at most 256",
        ));
    }
    let depth = first + chunk;
    let bench = Bench::new(runner, first, chunk, streams)?;
    let whole = DenseHeads::WHOLE;
    let whole_cache = bench.cache(runner, whole, depth)?;
    let whole_keys = bench.cells(whole, &whole_cache.0, 0)?;
    let whole_values = bench.cells(whole, &whole_cache.1, 1)?;
    let whole_prompt = bench.prompt(runner, whole, &whole_cache)?;
    let whole_query_turn = bench.rotate(runner, &bench.queries, QUERY_ROW, None)?;
    let chunk_keys = bench.keys[first * ROW..depth * ROW].to_vec();
    let whole_key_turn = bench.rotate(runner, &chunk_keys, ROW, None)?;
    let whole_step = bench.decode(runner, whole, false)?;
    let whole_verify = bench.decode(runner, whole, true)?;
    let mut answers = Vec::new();
    for heads in shares()? {
        let programs = heads.programs_over(streams)?;
        let label = format!(
            "keys {}..{}",
            heads.first_key,
            heads.first_key + heads.key_heads
        );
        let cache = bench.cache(runner, heads, depth)?;
        answers.push(ShareAnswer {
            program: programs.append,
            name: format!("append key cells {label} chunk={chunk}"),
            answered: bench.cells(heads, &cache.0, 0)?.all(),
            whole: whole_keys.of_heads(heads),
        });
        answers.push(ShareAnswer {
            program: programs.append,
            name: format!("append value cells {label} chunk={chunk}"),
            answered: bench.cells(heads, &cache.1, 1)?.all(),
            whole: whole_values.of_heads(heads),
        });
        answers.push(ShareAnswer {
            program: programs.prompt,
            name: format!("prompt attention {label} chunk={chunk}"),
            answered: bench.prompt(runner, heads, &cache)?,
            whole: Bench::queries_of(&whole_prompt, heads),
        });
        answers.push(ShareAnswer {
            program: Program::RotaryBatchedHeads,
            name: format!("query rotation {label} chunk={chunk}"),
            answered: bench.rotate(
                runner,
                &Bench::queries_of(&bench.queries, heads),
                heads.query_width(),
                Some(heads.query_heads()),
            )?,
            whole: Bench::queries_of(&whole_query_turn, heads),
        });
        answers.push(ShareAnswer {
            program: Program::RotaryBatchedHeads,
            name: format!("key rotation {label} chunk={chunk}"),
            answered: bench.rotate(
                runner,
                &bench.kv_of(&chunk_keys, heads),
                heads.kv_elements(),
                Some(heads.key_heads),
            )?,
            whole: bench.kv_of(&whole_key_turn, heads),
        });
        for (verify, whole_answer, program, road) in [
            (false, &whole_step, programs.fused, "fused step"),
            (true, &whole_verify, programs.rows, "verify rows"),
        ] {
            let (attended, keys, values) = bench.decode(runner, heads, verify)?;
            answers.push(ShareAnswer {
                program,
                name: format!("{road} attention {label} depth={depth}"),
                answered: attended,
                whole: Bench::queries_of(&whole_answer.0, heads),
            });
            answers.push(ShareAnswer {
                program: programs.fused,
                name: format!("{road} appended cells {label} depth={depth}"),
                answered: [keys.all(), values.all()].concat(),
                whole: [
                    whole_answer.1.of_heads(heads),
                    whole_answer.2.of_heads(heads),
                ]
                .concat(),
            });
        }
    }
    Ok(answers)
}

/// **Every spread of a row's slices beside one workgroup a slice**, over a history of `depth`
/// positions and the cache `streams` names: for the whole model's heads and every share of them,
/// a plain step's row and a verify pass's rows by the fused program at every power of two of
/// workgroups below the row's slices, each held to the same pass at one workgroup a slice (the
/// walk word zero, the program as it ran before a workgroup could walk); and the verify pass's rows
/// by the multi-row program, held to the fused program's. Answers one entry a comparison, its name
/// saying how many slices the rows were cut into.
///
/// A slice is folded the same way whichever workgroup walks it, and the multi-row program folds
/// the slices in the fused program's order: so every entry is equal bit for bit, and that is what
/// lets the workgroups follow the pass (`chunk::attention_spread`) while the slices stay the row's.
///
/// # Errors
///
/// What the card refuses.
pub fn dense_spread_answers(
    runner: &mut DispatchRunner,
    depth: usize,
    streams: CacheStreams,
) -> io::Result<Vec<ShareAnswer>> {
    let bench = Bench::new(runner, depth, 0, streams)?;
    let mut answers = Vec::new();
    let mut every = vec![DenseHeads::WHOLE];
    every.extend(shares()?);
    for heads in every {
        let programs = heads.programs_over(streams)?;
        let slices = attention_slices(
            (depth + 1) as u32,
            attention_decode_split(heads.query_heads()),
        )?;
        let label = format!(
            "keys {}..{} depth={depth} slices={slices}",
            heads.first_key,
            heads.first_key + heads.key_heads
        );
        for verify in [false, true] {
            let pass = if verify { "verify pass" } else { "step" };
            let (alone, _, _) = bench.decode_by(
                runner,
                heads,
                verify,
                AttentionRoad::Fused,
                AttentionSpread::Stated(slices),
            )?;
            let mut spread = slices / 2;
            while spread >= 1 {
                let (walked, _, _) = bench.decode_by(
                    runner,
                    heads,
                    verify,
                    AttentionRoad::Fused,
                    AttentionSpread::Stated(spread),
                )?;
                answers.push(ShareAnswer {
                    program: programs.fused,
                    name: format!("fused {pass} over {spread} workgroups a head pair, {label}"),
                    answered: walked,
                    whole: alone.clone(),
                });
                spread /= 2;
            }
            if verify {
                let (rows, _, _) = bench.decode_by(
                    runner,
                    heads,
                    true,
                    AttentionRoad::Rows,
                    AttentionSpread::Stated(slices),
                )?;
                answers.push(ShareAnswer {
                    program: programs.rows,
                    name: format!("verify rows beside the fused program's, {label}"),
                    answered: rows,
                    whole: alone,
                });
            }
        }
    }
    Ok(answers)
}
