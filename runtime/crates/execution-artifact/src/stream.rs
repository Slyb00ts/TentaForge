// =============================================================================
// File: stream.rs
// Description: The routed-stream resident profile's metadata (`qwen4-exp`, kind 14, ADR-0016 amendment of 2026-11-12, ADR-0068): the stream block of metadata version 8 (the router record, the residual-stream and indexer constants, the expert unit's layout, the n-gram table's constants and every table shard record), the closed source table of Qwen3.8-Flash-Next, version 3's source table of a member kept as stored (a llama.cpp `qwen4exp` GGUF or an MLX release: every tensor as the file stores it, the source's form recorded, the n-gram table read in place), the structural validation that holds a manifest to them, and the builders of its metadata and manifest.
// Example: let metadata = stream_resident_metadata(block, shape, snapshot, &identity, &spans)?;
// =============================================================================

//! **What this module is.** `qwen4-exp` (profile kind 14, recipe kind 14, schedule class 5, the
//! `decode-routed-stream` binding schema; ADR-0068 §13.4 and the ADR-0016 amendment of
//! 2026-11-12): Qwen3.8-Flash-Next, a hybrid of Gated DeltaNet and sparse attention over a residual
//! stream of four branches, a routed feed-forward of 512 experts a layer with a sigmoid-gated shared
//! expert, an n-gram table read at layer index 1, and one MTP layer.
//!
//! **What is resident, and how.** Three format rows, one per tensor family:
//!
//! - **`1 → 1`**, BF16 kept row-major exactly as stored: the gated residual maps (owner decision of
//!   2026-11-12), the router, the shared gate, the indexer, the GDN's small tensors, every norm, the
//!   PLE projections, the MTP maps, the embedding and the head.
//! - **`94 → 95`**, an **expert unit**: one expert's gate, up and down planes in the converted
//!   file's `quark-unit/1` form (each plane's row-major codes, element `2j` in the low nibble, then
//!   its E8M0 scales), re-laid at load into **`mxfp4-unit-r16`** (`tenta-w4a8`'s tile: 16 rows by
//!   one block of 32 a 272-byte tile, the gate-and-up plane `2I × H` with the gate rows first, then
//!   the down plane `H × I`), the same 2,613,248 page-padded bytes. A layer's units are one tensor
//!   `[unit bytes, units]`.
//! - **`180 → 95`**, a **dense MXFP4 matrix**: ggml's 17-byte blocks re-laid into the same tile, so
//!   the one W4A8 product reads experts and dense projections alike.
//!
//! Code 95 (`mxfp4`, resident layout) names the `mxfp4-unit-r16` tile under this profile: the row's
//! geometry (32-element blocks of 17 bytes, rows interleaved by 16) says so, as every profile's rows
//! say what their destination codes hold.
//!
//! **What is not resident.** The n-gram table is read in place from its files (owner decision 4),
//! never copied into the arena: the stream block records, for each of the 128 shards of each served
//! variant (BF16 in the export's shards, `Q4_0` in the converted table file), the file, its SHA-256,
//! where the shard lies, and the `tentaforge-model-tensor`/2 tree of the page-aligned region it
//! touches. The page checks a reader holds a page to are keyed by the loading process and are not
//! part of the artifact. The PLE's three `I64` buffers are the table's derivation, carried as the
//! block's constants and checked by the producer, not sources.
//!
//! **Placement.** Every source is in the weights span, in source order (byte order of the names),
//! each at the cursor rounded up to 4 KiB, so every expert unit starts and ends on a page in every
//! home. The constants span holds the metadata section alone.
//!
//! **A member kept as stored is version 3 of the profile** (ADR-0068 amendments of 2026-12-08, decision 2, and of
//! 2026-12-09, profile version 3): a llama.cpp `qwen4exp` GGUF (Qwen4-35B-A3B `Q4_K_M` first) or an MLX release
//! (`Qwen4-35B-A3B-oQ4e-mtp`) read by the release door. Its rows keep every tensor row-major exactly as the file stores
//! it: `F32` (0), `BF16` (1), `F16` (2), `Q4_K` (3), `Q6_K` (4), raw `Q8_0` (9) and an MLX affine matrix's code words
//! (184, a word a block), whose scales and biases are two more sources kept as stored. Its sources are the reader's
//! tensor names (no layer records, as Gemma 4's), the routed experts one 3-D tensor a plane or the merged
//! `ffn_gate_up_exps`; the family's grammar is `tenta-model-formats`' `read_qwen4exp`, and this module holds the
//! structure (names within the shape's blocks, each payload its dimensions' bytes, each affine matrix's three records
//! whole, the head, the final mixer's norm and the embedding by name). Its block carries no unit layout (six zero words
//! where a converted block's stand), then its [`StreamForm`] (llama.cpp's converter's conventions, or the checkpoint's),
//! then, in place of the shard records, one [`StreamTableTensor`]: `per_layer_token_embd.weight` in its file's row
//! encoding (`IQ4_NL`, or MLX affine rows over the release's shards), read in place through the system's file cache and
//! never a source.

use super::{
    CONSTANTS_SPAN_KIND, ConstructorLayout, MAX_RESIDENT_LAYER_RECORDS, MAX_SOURCES,
    ResidentLayerMetadata, ResidentMetadata, ResidentMetadataContext, ResidentMetadataSource,
    ResidentPlaneReference, ResidentRegionMetadata, WEIGHTS_SPAN_KIND, align_up, is_zero,
};
use crate::{
    ExecutionArtifactResult, Reader, ResidentFormatRecipe, Writer, checked_add, checked_string_len,
    refusal, try_vec_with_capacity,
};
use tenta_core_types::encoding_code::{MXFP4_RESIDENT, MXFP4_SOURCE};
use tenta_core_types::{ContentHash, ModelShape, MoeShape, RecurrenceShape, SchemaId, StreamShape};

use super::MoeMetadata;

/// The domain of metadata version 8, which only this profile carries.
pub const STREAM_METADATA_DOMAIN: &[u8; 27] = b"tentaforge-model-metadata/8";
/// The routed-stream schedule (ADR-0068 §13.4): a class of its own.
pub const STREAM_SCHEDULE_CLASS: u32 = 5;
/// **The binding schema every routed-stream manifest names** (ADR-0068 §13.4): its own id, so no
/// manifest of another class can be read as one of this class. Like `decode-v1` it has no fields.
pub const STREAM_BINDING_SCHEMA_ID: &str = "decode-routed-stream";
pub const STREAM_BINDING_SCHEMA_VERSION: u32 = 1;
/// **The canonical hash of that schema**, `binding-schema`/1 over `tenta-plan`'s canonical writer
/// (`BindingSchema::seal("decode-routed-stream", 1, [], [])`). Pinned here, because this crate does
/// not depend on `tenta-plan`; `tenta-serving`'s test `the_stream_binding_schema_is_the_pinned_one`
/// seals the schema and compares it with this digest.
pub const STREAM_BINDING_SCHEMA_DIGEST: [u8; 32] = [
    0x2a, 0xa6, 0x59, 0x95, 0x7e, 0x98, 0xe4, 0x88, 0xb3, 0xff, 0xb1, 0x99, 0xc9, 0x45, 0x6b, 0x9e,
    0xbf, 0x4f, 0xcf, 0x6f, 0x34, 0x7b, 0xae, 0xd5, 0xd2, 0x14, 0x65, 0xe7, 0x63, 0xee, 0x56, 0xdf,
];
/// The architecture name a routed-stream manifest declares (the converted file's
/// `general.architecture`).
pub const STREAM_ARCHITECTURE: &str = "qwen4exp";
/// A layer of Gated DeltaNet and a routed feed-forward (`layer_kind` 6).
pub const ROUTED_RECURRENT_LAYER: u32 = 6;
/// A layer of sparse attention (QSA) and a routed feed-forward (`layer_kind` 7): every fourth main
/// layer, and the MTP layer.
pub const ROUTED_SPARSE_ATTENTION_LAYER: u32 = 7;

/// `qk_norm` of the router record: an RMS norm of each head of the query and the key, its weight
/// zero-centred (the stored `w`, applied as `1 + w`).
pub const QK_NORM_PER_HEAD_ZERO_CENTRED: u32 = 2;

/// The encoding of a BF16 tensor kept as stored: fixed code 1, row-major, source and destination.
pub const STREAM_BF16_ENCODING: u32 = 1;
/// **The source encoding of an expert unit**: `mxfp4` row-major (registry ordinal 15, layout 0), the
/// converted file's `quark-unit/1` planes, which the file stores in an `I8` container.
pub const STREAM_UNIT_SOURCE: u32 = 94;

/// The weights span's tensors start on a 4 KiB page, as every expert unit must.
pub const STREAM_WEIGHT_ALIGNMENT: u64 = 4_096;
/// Rows a resident tile interleaves (`mxfp4-unit-r16`).
const TILE_ROW_GROUP: u64 = 16;
/// Elements under one E8M0 scale.
const TILE_BLOCK_ELEMENTS: u64 = 32;
/// Bytes of one row's block in the tile, and of one ggml `MXFP4` block: sixteen code bytes and the
/// E8M0 byte.
const MX_ROW_BLOCK_BYTES: u64 = 17;
/// Bytes of one resident tile: sixteen rows of one block.
const TILE_BYTES: u64 = TILE_ROW_GROUP * MX_ROW_BLOCK_BYTES;
/// An expert unit is padded to whole pages of this size.
const UNIT_PAGE_BYTES: u64 = 4_096;
/// The words of the stream record.
const STREAM_WORDS: usize = 14;
/// The words of the unit record.
const UNIT_WORDS: usize = 6;
/// The most shard records the block carries: 128 shards of up to four variants.
const MAX_SHARD_RECORDS: usize = 512;
/// The longest file name a shard record carries.
const MAX_SHARD_FILE: usize = 128;

/// `field_role` 61 to 64: the attention sub-block's gated residual (`attn_hyper_connection`): the
/// write scalars, the grouped norm, the read map down and up.
pub const ATTENTION_RESIDUAL_ROLES: [u32; 4] = [61, 62, 63, 64];
/// `field_role` 65 to 68: the feed-forward sub-block's gated residual (`mlp_hyper_connection`).
pub const FEED_FORWARD_RESIDUAL_ROLES: [u32; 4] = [65, 66, 67, 68];
/// `field_role` 69: a layer's routed expert units, `[unit bytes, experts]`.
pub const EXPERT_UNITS_ROLE: u32 = 69;
/// `field_role` 70: a layer's shared expert unit, `[unit bytes, 1]`.
pub const SHARED_EXPERT_UNIT_ROLE: u32 = 70;
/// `field_role` 71: the router, `[hidden, experts]` BF16.
pub const STREAM_ROUTER_ROLE: u32 = 71;
/// `field_role` 72: the shared expert's sigmoid gate, `[hidden, 1]` BF16.
pub const SHARED_EXPERT_GATE_ROLE: u32 = 72;
/// `field_role` 73 to 81: a Gated DeltaNet layer's `in_proj_qkv`, `in_proj_z`, `out_proj` (MXFP4),
/// `in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias` and the output norm (BF16).
pub const DELTA_NET_ROLES: [u32; 9] = [73, 74, 75, 76, 77, 78, 79, 80, 81];
/// `field_role` 82 to 90: a sparse attention layer's `q_proj` (gated), `k_proj`, `v_proj`, `o_proj`
/// (MXFP4), `q_norm`, `k_norm`, the indexer's `index_qk_proj` and its two norms (BF16).
pub const SPARSE_ATTENTION_ROLES: [u32; 9] = [82, 83, 84, 85, 86, 87, 88, 89, 90];
/// `field_role` 91 to 96: the n-gram layer's `key_proj`, `value_proj`, `conv1d` and its three norms
/// (BF16), on the table layer alone.
pub const NGRAM_LAYER_ROLES: [u32; 6] = [91, 92, 93, 94, 95, 96];
/// The roles this profile names, every other profile refuses.
pub const STREAM_ROLES: core::ops::RangeInclusive<u32> = 61..=96;

/// **The router record of metadata version 8** for a shape's routed block: ADR-0066 §2's twenty words, as
/// version 6 lays them, with the family's one rule (the reference code's, transformers `qwen4_moe` /
/// `qwen4_exp` read on 2026-12-08: `Qwen4MoeTextTopKRouter`): a softmax in `f32` over every expert, the top `k`
/// probabilities renormalised to sum one (`norm_topk_prob`, true), scale 1.0, no bias, no groups, SwiGLU experts,
/// one sigmoid-gated shared expert, every layer routed, a per-head zero-centred Q/K norm, rotate-half, ties to the
/// lower index. Only the counts and widths are the file's; the MTP layer's router has the same record.
#[must_use]
pub const fn stream_router(moe: &MoeShape) -> MoeMetadata {
    MoeMetadata {
        expert_count: moe.expert_count as u32,
        top_k: moe.top_k as u32,
        expert_width: moe.expert_width as u32,
        shared_experts: moe.shared_experts as u32,
        shared_width: moe.shared_width as u32,
        shared_gate: moe.shared_gate as u32,
        moe_layers: moe.moe_layers as u32,
        leading_dense_layers: 0,
        scoring: super::SCORING_SOFTMAX,
        softmax_scope: super::SCOPE_ALL_EXPERTS,
        normalise_topk: 1,
        routed_scale_bits: 0x3f80_0000,
        selection_bias: 0,
        expert_groups: 0,
        kept_groups: 0,
        group_score: 0,
        expert_form: super::EXPERT_FORM_SWIGLU,
        qk_norm: QK_NORM_PER_HEAD_ZERO_CENTRED,
        rotary_form: super::ROTARY_ROTATE_HALF,
        tie_break: super::TIE_BREAK_LOWER_INDEX,
    }
}

/// Qwen3.8-Flash-Next's router record: [`stream_router`] of its routed block (512 experts, 10 used, 640 wide,
/// one shared expert of 640, 48 routed layers).
#[must_use]
pub const fn flash_next_router() -> MoeMetadata {
    stream_router(&MoeShape {
        expert_count: 512,
        top_k: 10,
        expert_width: 640,
        shared_experts: 1,
        shared_width: 640,
        moe_layers: 48,
        shared_gate: true,
    })
}

/// **The expert unit's layout** (ADR-0068 §4.1, `mxfp4-unit-r16`): the unit's page-padded bytes, the
/// bytes of its two planes, the rows a tile interleaves and a tile's bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamUnitLayout {
    /// Bytes of one unit, padded to whole 4 KiB pages (2,613,248).
    pub unit_bytes: u32,
    /// Bytes of the two planes (2,611,200).
    pub payload_bytes: u32,
    /// Rows one tile interleaves (16).
    pub tile_rows: u32,
    /// Bytes of one tile (272).
    pub tile_bytes: u32,
    /// Bytes of the gate-and-up plane, `2I × H` (1,740,800).
    pub gate_up_bytes: u32,
    /// Bytes of the down plane, `H × I` (870,400).
    pub down_bytes: u32,
}

impl StreamUnitLayout {
    /// **The layout of an expert of `hidden` and `intermediate`**, both whole blocks and the planes'
    /// rows whole tiles, or `None`.
    #[must_use]
    pub fn of(hidden: u64, intermediate: u64) -> Option<Self> {
        if hidden == 0
            || intermediate == 0
            || !hidden.is_multiple_of(TILE_BLOCK_ELEMENTS)
            || !intermediate.is_multiple_of(TILE_BLOCK_ELEMENTS)
            || !hidden.is_multiple_of(TILE_ROW_GROUP)
        {
            return None;
        }
        let plane = |rows: u64, columns: u64| {
            rows.checked_div(TILE_ROW_GROUP)?
                .checked_mul(columns / TILE_BLOCK_ELEMENTS)?
                .checked_mul(TILE_BYTES)
        };
        let gate_up = plane(intermediate.checked_mul(2)?, hidden)?;
        let down = plane(hidden, intermediate)?;
        let payload = gate_up.checked_add(down)?;
        let unit = payload
            .div_ceil(UNIT_PAGE_BYTES)
            .checked_mul(UNIT_PAGE_BYTES)?;
        Some(Self {
            unit_bytes: u32::try_from(unit).ok()?,
            payload_bytes: u32::try_from(payload).ok()?,
            tile_rows: TILE_ROW_GROUP as u32,
            tile_bytes: TILE_BYTES as u32,
            gate_up_bytes: u32::try_from(gate_up).ok()?,
            down_bytes: u32::try_from(down).ok()?,
        })
    }

    /// The row groups of one unit's two planes: `(2I + H) / 16`.
    #[must_use]
    pub const fn row_groups(&self, hidden: u64, intermediate: u64) -> u64 {
        (2 * intermediate + hidden) / TILE_ROW_GROUP
    }

    const fn words(&self) -> [u32; UNIT_WORDS] {
        [
            self.unit_bytes,
            self.payload_bytes,
            self.tile_rows,
            self.tile_bytes,
            self.gate_up_bytes,
            self.down_bytes,
        ]
    }
}

/// **The n-gram table's constants** (F0 note §5.2): `heads` sub-tables of trigram and bigram ids
/// hashed by `multipliers`, each `sizes[h]` rows at `offsets[h]`, the table padded to a multiple of
/// `divisor`, the multipliers drawn from `seed`; `eos` is the end-of-text id the hash treats apart.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamTable {
    /// The longest n-gram hashed (3: trigrams, then bigrams).
    pub order: u32,
    /// Sub-tables an n-gram order holds (8).
    pub heads_per_order: u32,
    /// The base the sub-table sizes are the primes above (20,000,000).
    pub base: u64,
    /// The row multiple the table is padded to (128).
    pub divisor: u32,
    /// The seed of the hash multipliers (1,234).
    pub seed: u64,
    /// Shards the table is cut into (128).
    pub parts: u32,
    /// The end-of-text id (248,044).
    pub eos: u32,
    /// Rows of each sub-table (one a head).
    pub sizes: Vec<u64>,
    /// The first row of each sub-table.
    pub offsets: Vec<u64>,
    /// The hash multipliers, one an order.
    pub multipliers: Vec<u64>,
}

impl StreamTable {
    /// **Qwen3.8-Flash-Next's table** (`config.json`; the one derivation of `tenta-ngram`, which its test holds to
    /// the checkpoint's buffers), in 128 shards, its end-of-text id 248,044.
    ///
    /// # Panics
    ///
    /// Never: the derivation of a published configuration.
    #[must_use]
    #[allow(
        clippy::expect_used,
        reason = "a published configuration, held by the tests"
    )]
    pub fn flash_next() -> Self {
        let config = tenta_ngram::NgramConfig::flash_next();
        let hash = tenta_ngram::NgramHash::derive(&config, 248_044).expect("Flash-Next's table");
        Self::of_hash(&hash, config.base, config.divisor as u32, config.seed, 128)
    }

    /// **The table of `hash`** in `parts` shards. `base`, `divisor` and `seed` are the configuration's words where the
    /// source states them (a checkpoint's `config.json`), and the block is then held to their derivation; a file that
    /// states only its buffers (llama.cpp's `qwen4exp.ple.*`) records zero for the three, and its buffers are its own
    /// (ADR-0068 amendment of 2026-12-08: never recomputed from a seed).
    #[must_use]
    pub fn of_hash(
        hash: &tenta_ngram::NgramHash,
        base: u64,
        divisor: u32,
        seed: u64,
        parts: u32,
    ) -> Self {
        let (multipliers, sizes, offsets) = hash.constants();
        Self {
            order: hash.order() as u32,
            heads_per_order: hash.heads_per_order() as u32,
            base,
            divisor,
            seed,
            parts,
            eos: hash.eos(),
            sizes: sizes.to_vec(),
            offsets: offsets.to_vec(),
            multipliers: multipliers
                .iter()
                .map(|value| value.cast_unsigned())
                .collect(),
        }
    }

    /// **The hash this table's buffers state** over `rows` padded rows.
    ///
    /// # Errors
    ///
    /// Buffers that are not a table (`tenta_ngram::NgramHash::from_buffers`).
    pub fn hash(&self, rows: u64) -> ExecutionArtifactResult<tenta_ngram::NgramHash> {
        tenta_ngram::NgramHash::from_buffers(
            self.order as usize,
            self.heads_per_order as usize,
            &self.multipliers,
            &self.sizes,
            &self.offsets,
            rows,
            self.eos,
        )
        .map_err(|error| refusal(&error.to_string()))
    }

    /// The rows the table holds, padded to its divisor (`None` where the block records no divisor).
    #[must_use]
    pub fn padded_rows(&self) -> Option<u64> {
        if self.divisor == 0 {
            return None;
        }
        let total = self
            .sizes
            .iter()
            .try_fold(0_u64, |total, size| total.checked_add(*size))?;
        let divisor = u64::from(self.divisor);
        total.div_ceil(divisor).checked_mul(divisor)
    }
}

/// `encoding` of a shard record: the export's BF16 rows, read in place from its shards.
pub const TABLE_ROWS_BF16: u32 = 0;
/// `encoding` of a shard record: the converter's `Q4_0` rows (ADR-0068 §1.4), read in place from the
/// table file.
pub const TABLE_ROWS_Q4_0: u32 = 1;

/// **Where one shard of one table variant lies** (owner decision 4: read in place): the file (named
/// in its directory) and its SHA-256, the shard's first byte, its rows and stride, and the
/// page-aligned region of the file it touches with that region's `tentaforge-model-tensor`/2 tree
/// over 1 MiB leaves, which a load verifies before it reads a page of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamTableShard {
    /// `TABLE_ROWS_BF16` or `TABLE_ROWS_Q4_0`.
    pub encoding: u32,
    /// The shard's index along the rows (`rows * shard` is its first row).
    pub shard: u32,
    pub file: String,
    pub file_sha256: [u8; 32],
    pub offset: u64,
    pub rows: u64,
    pub stride: u64,
    pub region_offset: u64,
    pub region_length: u64,
    pub region_tree: [u8; 32],
}

impl StreamTableShard {
    /// The bytes one row of `width` values takes under `encoding`, or `None` for another encoding.
    #[must_use]
    pub fn row_bytes(encoding: u32, width: u64) -> Option<u64> {
        match encoding {
            TABLE_ROWS_BF16 => width.checked_mul(2),
            TABLE_ROWS_Q4_0 if width.is_multiple_of(TILE_BLOCK_ELEMENTS) => {
                (width / TILE_BLOCK_ELEMENTS).checked_mul(18)
            }
            _ => None,
        }
    }

    fn encode(&self, writer: &mut Writer) -> ExecutionArtifactResult<()> {
        writer.u32(self.encoding);
        writer.u32(self.shard);
        writer.string_u16(&self.file)?;
        writer.bytes(&self.file_sha256);
        writer.u64(self.offset);
        writer.u64(self.rows);
        writer.u64(self.stride);
        writer.u64(self.region_offset);
        writer.u64(self.region_length);
        writer.bytes(&self.region_tree);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> ExecutionArtifactResult<Self> {
        let encoding = reader.u32()?;
        let shard = reader.u32()?;
        let file = reader.string_u16()?;
        let digest = |reader: &mut Reader<'_>| -> ExecutionArtifactResult<[u8; 32]> {
            reader
                .take(32)?
                .try_into()
                .map_err(|_| refusal("a shard digest is truncated"))
        };
        let file_sha256 = digest(reader)?;
        Ok(Self {
            encoding,
            shard,
            file,
            file_sha256,
            offset: reader.u64()?,
            rows: reader.u64()?,
            stride: reader.u64()?,
            region_offset: reader.u64()?,
            region_length: reader.u64()?,
            region_tree: digest(reader)?,
        })
    }

    fn encoded_len(&self) -> ExecutionArtifactResult<usize> {
        let mut length = 8;
        checked_string_len(&mut length, &self.file)?;
        checked_add(&mut length, 32 + 5 * 8 + 32)?;
        Ok(length)
    }

    /// **Admits the record as shard `shard` of the variant `encoding`** of a table of `rows_per_shard`
    /// rows a shard, `width` values a row: its rows, stride and the region it touches (the pages
    /// from the shard's first byte to its last, a short last page only where the file ends).
    fn admit(
        &self,
        encoding: u32,
        shard: u32,
        rows_per_shard: u64,
        width: u64,
    ) -> ExecutionArtifactResult<()> {
        let stride = Self::row_bytes(encoding, width)
            .ok_or_else(|| refusal("a table shard's encoding is not one this profile reads"))?;
        let end = self
            .rows
            .checked_mul(stride)
            .and_then(|length| length.checked_add(self.offset))
            .ok_or_else(|| refusal("a table shard lies past the address space"))?;
        let region_end = self
            .region_offset
            .checked_add(self.region_length)
            .ok_or_else(|| refusal("a table shard's region overflows"))?;
        let page_end = end
            .div_ceil(UNIT_PAGE_BYTES)
            .checked_mul(UNIT_PAGE_BYTES)
            .ok_or_else(|| refusal("a table shard's region overflows"))?;
        if self.encoding != encoding
            || self.shard != shard
            || self.rows != rows_per_shard
            || self.stride != stride
            || self.file.is_empty()
            || self.file.len() > MAX_SHARD_FILE
            || !self
                .file
                .bytes()
                .all(|byte| byte.is_ascii_graphic() && byte != b'/' && byte != b'\\')
            || self.file.starts_with('.')
            || is_zero(&self.file_sha256)
            || is_zero(&self.region_tree)
            || self.region_offset != self.offset / UNIT_PAGE_BYTES * UNIT_PAGE_BYTES
            || region_end < end
            || region_end > page_end
            || self.region_length == 0
        {
            return Err(refusal(
                "a table shard record is not the shard the table's constants place",
            ));
        }
        Ok(())
    }
}

/// The one tensor a llama.cpp `qwen4exp` file stores its n-gram table in (`width × rows`, any row encoding).
pub const STREAM_TABLE_TENSOR: &str = "per_layer_token_embd.weight";

/// **The n-gram table of a GGUF member, one tensor of the file** (ADR-0068 amendment of 2026-12-08, decisions 2 and 8):
/// the tensor's name, its rows' encoding (`IQ4_NL` in the published `Q4_K_M` and `Q8_0` files), the absolute byte offset
/// of its row zero in the file, its rows and their stride, and the reader's SHA-256 of its payload (the digest of the
/// tensor's `tentaforge-model-source`/1 hash, which admission took from the stream that hashed the whole file). The
/// table is never a source and never copied into the arena: it stays on the host and is read in place through the
/// system's file cache (`tenta_ngram::TableFile::whole`), as the converted artifact's shards are.
///
/// **An MLX release's table** (ADR-0068 amendment of 2026-12-09) is the same record over the release's virtual stream:
/// its rows in MLX's affine encoding, `offset` and `stride` its codes' (row zero and bytes a row),
/// `parameter_offsets` the row zero of its scales and of its biases (each a row of `width / group` scalars), and the
/// digest the SHA-256 of the three tensors' digests, codes then scales then biases. Every other encoding states none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamTableTensor {
    pub name: String,
    pub encoding: tenta_ngram::RowEncoding,
    pub offset: u64,
    pub rows: u64,
    pub stride: u64,
    pub content_sha256: [u8; 32],
    pub parameter_offsets: Option<[u64; 2]>,
}

impl StreamTableTensor {
    fn encode(&self, writer: &mut Writer) -> ExecutionArtifactResult<()> {
        writer.string_u16(&self.name)?;
        writer.string_u16(&self.encoding.name())?;
        writer.u64(self.offset);
        writer.u64(self.rows);
        writer.u64(self.stride);
        writer.bytes(&self.content_sha256);
        // an affine table's scales and biases follow its record; no other encoding writes a byte more
        match (is_affine(self.encoding), self.parameter_offsets) {
            (true, Some([scales, biases])) => {
                writer.u64(scales);
                writer.u64(biases);
            }
            (false, None) => {}
            _ => {
                return Err(refusal(
                    "a table tensor states its scales and biases exactly when its rows are MLX affine",
                ));
            }
        }
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> ExecutionArtifactResult<Self> {
        let name = reader.string_u16()?;
        let encoding = tenta_ngram::RowEncoding::from_name(&reader.string_u16()?)
            .ok_or_else(|| refusal("the table tensor's row encoding is not a registered one"))?;
        let offset = reader.u64()?;
        let rows = reader.u64()?;
        let stride = reader.u64()?;
        let content_sha256 = reader
            .take(32)?
            .try_into()
            .map_err(|_| refusal("the table tensor's digest is truncated"))?;
        let parameter_offsets = if is_affine(encoding) {
            Some([reader.u64()?, reader.u64()?])
        } else {
            None
        };
        Ok(Self {
            name,
            encoding,
            offset,
            rows,
            stride,
            content_sha256,
            parameter_offsets,
        })
    }

    fn encoded_len(&self) -> ExecutionArtifactResult<usize> {
        let mut length = 0;
        checked_string_len(&mut length, &self.name)?;
        checked_string_len(&mut length, &self.encoding.name())?;
        checked_add(&mut length, 3 * 8 + 32)?;
        if self.parameter_offsets.is_some() {
            checked_add(&mut length, 2 * 8)?;
        }
        Ok(length)
    }

    /// **`(row zero, bytes a row)` of each part of a row** ([`tenta_ngram::RowEncoding::row_parts`]): the one tensor of a
    /// GGUF file, or an MLX release's codes, scales and biases. `None` where the record is not whole (an affine record
    /// without its parameters, a width that is not whole blocks).
    #[must_use]
    pub fn parts(&self, width: usize) -> Option<Vec<(u64, usize)>> {
        let parts = self.encoding.row_parts(width).ok()?;
        let offsets: Vec<u64> = match (parts.len(), self.parameter_offsets) {
            (1, None) => vec![self.offset],
            (3, Some([scales, biases])) => vec![self.offset, scales, biases],
            _ => return None,
        };
        (parts.first().map(|bytes| *bytes as u64) == Some(self.stride))
            .then(|| offsets.into_iter().zip(parts).collect())
    }

    /// **Admits the record as the table of `rows` rows of `width` values**: the one tensor's name, its rows, the stride
    /// its encoding gives a row, a digest and a span inside the address space.
    fn admit(&self, rows: u64, width: u64) -> ExecutionArtifactResult<()> {
        let parts = usize::try_from(width)
            .ok()
            .and_then(|width| self.parts(width));
        if self.name != STREAM_TABLE_TENSOR
            || self.rows != rows
            || parts.is_none()
            || is_zero(&self.content_sha256)
            || parts.iter().flatten().any(|(offset, bytes)| {
                self.rows
                    .checked_mul(*bytes as u64)
                    .and_then(|length| length.checked_add(*offset))
                    .is_none()
            })
        {
            return Err(refusal(
                "the table tensor record is not the table the stream block places",
            ));
        }
        Ok(())
    }

    /// **The byte ranges the table's rows take in the file**: its one tensor's, or an MLX release's codes', scales' and
    /// biases' (the parameters' rows `(row bytes − stride) / 2` each).
    #[must_use]
    pub fn spans(&self) -> Vec<(u64, u64)> {
        let range = |offset: u64, bytes: u64| {
            (
                offset,
                offset.saturating_add(self.rows.saturating_mul(bytes)),
            )
        };
        let mut spans = vec![range(self.offset, self.stride)];
        if let (
            Some(offsets),
            tenta_ngram::RowEncoding::MlxAffine {
                bits,
                group,
                parameter,
            },
        ) = (self.parameter_offsets, self.encoding)
        {
            // a row of `stride` code bytes holds `stride · 8 / bits` values, a scale and a bias a group of them
            let groups = self.stride * 8 / u64::from(bits) / u64::from(group);
            for offset in offsets {
                spans.push(range(offset, groups * parameter.bytes() as u64));
            }
        }
        spans
    }
}

/// Whether a table's rows are MLX affine (three parts a row).
const fn is_affine(encoding: tenta_ngram::RowEncoding) -> bool {
    matches!(encoding, tenta_ngram::RowEncoding::MlxAffine { .. })
}

/// **The conventions a stored member's tensors follow** (ADR-0068 amendment of 2026-12-09, profile `qwen4-exp` version
/// 3), written in its stream block so a load turns each vector into what the kernels read (`StreamConvention`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamForm {
    /// **llama.cpp's converter's** (a `qwen4exp` GGUF): every zero-centred RMS norm's gain stored as `1 + w`, `ssm_a` as
    /// `−exp(A_log)`, the Gated DeltaNet's value heads tiled, a pair of matrices merged or split as the file chose.
    LlamaCpp,
    /// **The checkpoint's, as stored** (an MLX or Hugging Face release read by the release door): the gains `w`,
    /// `ssm_a` as `A_log`, the value heads grouped by key head, the indexer's query and key joined.
    Checkpoint,
}

impl StreamForm {
    /// The form's word in the block.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::LlamaCpp => 0,
            Self::Checkpoint => 1,
        }
    }

    /// The form a block's word names.
    #[must_use]
    pub const fn of_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::LlamaCpp),
            1 => Some(Self::Checkpoint),
            _ => None,
        }
    }
}

/// **What the block's sources are** (ADR-0068 amendment of 2026-12-08, decision 1: Flash-Next's units are one encoding of
/// the family, not the family).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamEncoding {
    /// **Qwen3.8-Flash-Next's converted artifact** (ADR-0068): the closed source table of the checkpoint's names, the
    /// expert units of `unit`'s layout and the dense MXFP4 matrices in the `mxfp4-unit-r16` tile, BF16 as stored, and the
    /// n-gram table's 128 BF16 shards in order then its 128 `Q4_0` shards in order (profile `qwen4-exp` version 1).
    Converted {
        unit: StreamUnitLayout,
        shards: Vec<StreamTableShard>,
    },
    /// **A member kept as stored** (profile `qwen4-exp` version 3): a llama.cpp `qwen4exp` GGUF (decision 2 of the
    /// amendment of 2026-12-08) or an MLX release (the amendment of 2026-12-09): every tensor of the file but the table a
    /// source under the reader's name, kept in the encoding the file stores it in, byte for byte (an MLX affine matrix
    /// as its code words, its scales and its biases, three sources); `form` the conventions they follow; the table one
    /// tensor of the file (or the release's three), read in place.
    Stored {
        form: StreamForm,
        table: StreamTableTensor,
    },
}

/// **The stream block of metadata version 8**: the router record, the residual-stream and indexer
/// constants (ABI 47's stream shape block, word for word), the n-gram table's constants, and what the sources are: the
/// expert unit's layout and every table shard record of a converted artifact, or a stored member's form and table tensor.
///
/// On the wire a converted artifact's block is the one version 8 always held (its golden is unchanged); a stored member's
/// writes six zero words where the unit's layout stands (no layout has a zero unit), then its form's word, then its
/// table tensor's record where the shard records' count and records stand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamMetadata {
    pub router: MoeMetadata,
    pub stream: StreamShape,
    pub table: StreamTable,
    pub encoding: StreamEncoding,
}

/// **Qwen3.8-Flash-Next's stream shape** (ADR-0068 §13.1's column; the converter writes it word for
/// word under `qwen4exp.stream.`).
#[must_use]
pub const fn flash_next_stream() -> StreamShape {
    StreamShape {
        branches: 4,
        branch_rank: 320,
        index_heads: 4,
        index_kv_heads: 1,
        index_head_dim: 128,
        index_budget: 2_048,
        index_block: 4,
        table_layer: 1,
        table_rows: 320_001_536,
        table_width: 160,
        table_heads: 16,
        table_conv_kernel: 4,
        table_conv_dilation: 3,
        draft_layers: 1,
    }
}

/// **The closed shape this version admits**: Qwen3.8-Flash-Next's text model (the converted file's
/// header): 48 layers of width 2,560, every fourth sparse attention of 24 query heads over two key
/// heads of 256 (a rotary of 64), the rest Gated DeltaNet of 16 key and 48 value heads of 128 with a
/// kernel of 4; context 262,144; vocabulary 248,320; the router record's routed block and the
/// stream block. `feed_forward` is the expert width (the model has no dense feed-forward).
#[must_use]
pub const fn flash_next_shape() -> ModelShape {
    let router = flash_next_router();
    ModelShape {
        kv_layout: None,
        layers: 48,
        hidden: 2_560,
        feed_forward: 640,
        query_heads: 24,
        kv_heads: 2,
        head_dim: 256,
        kv_elements: 512,
        rotary_dim: 64,
        rope_base: 10_000_000.0,
        epsilon: 1.0e-6,
        context: 262_144,
        vocabulary: 248_320,
        recurrence: Some(RecurrenceShape {
            gdp: None,
            state: 128,
            key_heads: 16,
            value_heads: 48,
            conv_kernel: 4,
            full_attention_interval: 4,
        }),
        moe: Some(MoeShape {
            expert_count: router.expert_count as usize,
            top_k: router.top_k as usize,
            expert_width: router.expert_width as usize,
            shared_experts: router.shared_experts as usize,
            shared_width: router.shared_width as usize,
            moe_layers: router.moe_layers as usize,
            shared_gate: true,
        }),
        stream: Some(flash_next_stream()),
    }
}

/// **The shapes profile kind 14 admits** (ADR-0068 amendment of 2026-12-08: shape-general, every width the file's
/// own): a hybrid of Gated DeltaNet and sparse attention (a recurrence whose value heads are whole key groups, a gated
/// query of whole key/value groups, a rotary of even width inside the head and inside the indexer's head), a routed
/// feed-forward in every layer with one sigmoid-gated shared expert as wide as a routed expert (a converted artifact's
/// block further needs the widths' unit layout, [`StreamMetadata::of_shape`]), the
/// residual stream's block (more than one branch, an indexer of whole key groups whose budget is whole blocks, one
/// n-gram table of `table_heads · table_width = hidden` values at a recurrent layer, at most one drafter layer), and
/// every layer record within the metadata's bound. Qwen3.8-Flash-Next and Qwen4-35B-A3B are two of its members.
///
/// # Errors
///
/// The first rule the shape breaks, by name.
pub fn admit_stream_shape(shape: &ModelShape) -> ExecutionArtifactResult<()> {
    let refuse = |why: &str| {
        Err(refusal(&format!(
            "qwen4-exp does not admit the shape: {why}"
        )))
    };
    let (Some(recurrence), Some(moe), Some(stream)) = (
        shape.recurrence.as_ref(),
        shape.moe.as_ref(),
        shape.stream.as_ref(),
    ) else {
        return refuse("it lacks its recurrence, routed or stream block");
    };
    if shape.layers == 0
        || shape.layers + stream.draft_layers > MAX_RESIDENT_LAYER_RECORDS
        || stream.draft_layers > 1
    {
        return refuse("its layers and drafter layers are not within the metadata's records");
    }
    if shape.hidden == 0
        || shape.vocabulary == 0
        || shape.kv_heads == 0
        || shape.query_heads == 0
        || !shape.query_heads.is_multiple_of(shape.kv_heads)
        || shape.kv_elements != shape.kv_heads * shape.head_dim
        || shape.rotary_dim == 0
        || !shape.rotary_dim.is_multiple_of(2)
        || shape.rotary_dim > shape.head_dim
        || shape.rotary_dim > stream.index_head_dim
    {
        return refuse("its attention heads, key/value width or rotary width");
    }
    if recurrence.key_heads == 0
        || recurrence.state == 0
        || recurrence.conv_kernel == 0
        || !recurrence.value_heads.is_multiple_of(recurrence.key_heads)
        || recurrence.full_attention_interval < 2
    {
        return refuse("its recurrence");
    }
    if moe.moe_layers != shape.layers
        || moe.shared_experts != 1
        || !moe.shared_gate
        || moe.shared_width != moe.expert_width
        || moe.top_k == 0
        || moe.top_k > moe.expert_count
        || shape.feed_forward != moe.expert_width
    {
        return refuse(
            "its routed block: every layer routed, one gated shared expert of a unit's widths",
        );
    }
    if stream.branches < 2
        || stream.branch_rank == 0
        || stream.index_kv_heads == 0
        || !stream.index_heads.is_multiple_of(stream.index_kv_heads)
        || stream.index_block < 2
        || !stream.index_budget.is_multiple_of(stream.index_block)
        || stream.table_width * stream.table_heads != shape.hidden
        || stream.table_layer >= shape.layers
        || recurrence.attends(stream.table_layer)
        || stream.table_conv_kernel == 0
        || stream.table_conv_dilation < 2
    {
        return refuse("its residual stream, indexer or n-gram table");
    }
    Ok(())
}

fn stream_words(stream: &StreamShape) -> [u64; STREAM_WORDS] {
    [
        stream.branches,
        stream.branch_rank,
        stream.index_heads,
        stream.index_kv_heads,
        stream.index_head_dim,
        stream.index_budget,
        stream.index_block,
        stream.table_layer,
        stream.table_rows,
        stream.table_width,
        stream.table_heads,
        stream.table_conv_kernel,
        stream.table_conv_dilation,
        stream.draft_layers,
    ]
    .map(|word| word as u64)
}

impl StreamMetadata {
    /// **The block of a routed-stream shape** with its table and the shard records `shards`.
    ///
    /// # Errors
    ///
    /// A shape without its routed and stream blocks, or whose unit layout does not exist.
    pub fn of_shape(
        shape: &ModelShape,
        table: StreamTable,
        shards: Vec<StreamTableShard>,
    ) -> ExecutionArtifactResult<Self> {
        let moe = shape
            .moe
            .as_ref()
            .ok_or_else(|| refusal("the shape carries no routed block"))?;
        let stream = shape
            .stream
            .ok_or_else(|| refusal("the shape carries no stream block"))?;
        Ok(Self {
            router: stream_router(moe),
            stream,
            table,
            encoding: StreamEncoding::Converted {
                unit: StreamUnitLayout::of(shape.hidden as u64, moe.expert_width as u64)
                    .ok_or_else(|| refusal("the expert unit has no layout"))?,
                shards,
            },
        })
    }

    /// **The block of a member of `shape` kept as stored**, its tensors in `form`, with its table and the table's
    /// tensor `tensor` ([`StreamEncoding::Stored`]).
    ///
    /// # Errors
    ///
    /// A shape without its routed and stream blocks.
    pub fn of_stored(
        shape: &ModelShape,
        table: StreamTable,
        form: StreamForm,
        tensor: StreamTableTensor,
    ) -> ExecutionArtifactResult<Self> {
        let moe = shape
            .moe
            .as_ref()
            .ok_or_else(|| refusal("the shape carries no routed block"))?;
        let stream = shape
            .stream
            .ok_or_else(|| refusal("the shape carries no stream block"))?;
        Ok(Self {
            router: stream_router(moe),
            stream,
            table,
            encoding: StreamEncoding::Stored {
                form,
                table: tensor,
            },
        })
    }

    /// The expert unit's layout of a converted artifact; `None` for a stored member, whose experts are the file's planes.
    #[must_use]
    pub const fn unit(&self) -> Option<&StreamUnitLayout> {
        match &self.encoding {
            StreamEncoding::Converted { unit, .. } => Some(unit),
            StreamEncoding::Stored { .. } => None,
        }
    }

    /// The table shard records of a converted artifact; none for a stored member.
    #[must_use]
    pub fn shards(&self) -> &[StreamTableShard] {
        match &self.encoding {
            StreamEncoding::Converted { shards, .. } => shards,
            StreamEncoding::Stored { .. } => &[],
        }
    }

    /// The table's tensor of a stored member; `None` for a converted artifact.
    #[must_use]
    pub const fn table_tensor(&self) -> Option<&StreamTableTensor> {
        match &self.encoding {
            StreamEncoding::Converted { .. } => None,
            StreamEncoding::Stored { table, .. } => Some(table),
        }
    }

    /// The conventions a stored member's tensors follow; `None` for a converted artifact.
    #[must_use]
    pub const fn form(&self) -> Option<StreamForm> {
        match &self.encoding {
            StreamEncoding::Converted { .. } => None,
            StreamEncoding::Stored { form, .. } => Some(*form),
        }
    }

    /// Whether the block is a stored member's (profile `qwen4-exp` version 3).
    #[must_use]
    pub const fn is_stored(&self) -> bool {
        matches!(self.encoding, StreamEncoding::Stored { .. })
    }

    /// **The block of Qwen3.8-Flash-Next** with the shard records `shards`.
    ///
    /// # Errors
    ///
    /// A shape whose unit layout does not exist.
    pub fn flash_next(shards: Vec<StreamTableShard>) -> ExecutionArtifactResult<Self> {
        Self::of_shape(&flash_next_shape(), StreamTable::flash_next(), shards)
    }

    /// **Admits a block of `shape`** (ADR-0068 amendment of 2026-12-08: kind 14 is shape-general): the shape
    /// [`admit_stream_shape`] admits; the router record [`stream_router`]'s of its routed block, the stream block its
    /// stream block, the unit layout its widths'; the table's buffers a table of the stream's heads and padded rows, its
    /// order the convolution's dilation, and held to their derivation where the block records one (`base` not zero);
    /// the shard records every shard of both table variants (BF16 then `Q4_0`), the `Q4_0` shards in one file, back to
    /// back; a stored member's table one shard, its tensor's record that table's ([`StreamEncoding::Stored`]).
    pub fn admit(&self, shape: &ModelShape) -> ExecutionArtifactResult<()> {
        admit_stream_shape(shape)?;
        // a converted block's unit is its widths' layout, which must exist; a stored member's experts are its file's planes
        let closed = match &self.encoding {
            StreamEncoding::Converted { .. } => {
                Self::of_shape(shape, self.table.clone(), Vec::new())?
            }
            StreamEncoding::Stored { form, table } => {
                Self::of_stored(shape, self.table.clone(), *form, table.clone())?
            }
        };
        if self.router != closed.router
            || self.stream != closed.stream
            || self.unit().is_some_and(|unit| Some(unit) != closed.unit())
        {
            return Err(refusal(
                "the stream block is not the one profile qwen4-exp defines for its shape",
            ));
        }
        let table_rows = self.stream.table_rows as u64;
        let hash = self.table.hash(table_rows)?;
        if hash.heads() != self.stream.table_heads
            || self.table.order as usize != self.stream.table_conv_dilation
        {
            return Err(refusal(
                "the table's heads or order are not the stream block's",
            ));
        }
        if self.table.base != 0 {
            // a base past the rows the block states is no derivation of them; refusing it first keeps the prime
            // search bounded by the table
            if self.table.base > table_rows {
                return Err(refusal(
                    "the table's base is past the rows the stream block states",
                ));
            }
            let derived = tenta_ngram::NgramHash::derive(
                &tenta_ngram::NgramConfig {
                    vocabulary: shape.vocabulary as u64,
                    order: self.table.order as usize,
                    heads_per_order: self.table.heads_per_order as usize,
                    base: self.table.base,
                    divisor: u64::from(self.table.divisor),
                    seed: self.table.seed,
                    ple_index: 0,
                },
                self.table.eos,
            )
            .map_err(|error| refusal(&error.to_string()))?;
            if derived != hash || Some(table_rows) != self.table.padded_rows() {
                return Err(refusal(
                    "the table's buffers are not the derivation the block records",
                ));
            }
        }
        let parts = u64::from(self.table.parts);
        if parts == 0 || !table_rows.is_multiple_of(parts) {
            return Err(refusal("the table's rows are not its shards' rows"));
        }
        let width = self.stream.table_width as u64;
        if let StreamEncoding::Stored { table, .. } = &self.encoding {
            if parts != 1 {
                return Err(refusal("a stored member's table is one tensor, one shard"));
            }
            return table.admit(table_rows, width);
        }
        let shards = self.shards();
        let rows = table_rows;
        let per_shard = rows / parts;
        let variants = [TABLE_ROWS_BF16, TABLE_ROWS_Q4_0];
        if shards.len() != variants.len() * self.table.parts as usize {
            return Err(refusal(
                "the stream block does not record every shard of both table variants",
            ));
        }
        for (index, record) in shards.iter().enumerate() {
            let variant = variants
                .get(index / self.table.parts as usize)
                .copied()
                .ok_or_else(|| refusal("a shard record past the variants"))?;
            let shard = u32::try_from(index % self.table.parts as usize)
                .map_err(|_| refusal("a shard index exceeds limit"))?;
            record.admit(variant, shard, per_shard, width)?;
        }
        let q4 = shards.get(self.table.parts as usize..).unwrap_or_default();
        if q4.windows(2).any(|pair| {
            matches!(pair, [left, right] if left.file != right.file
                || left.file_sha256 != right.file_sha256
                || left
                    .rows
                    .saturating_mul(left.stride)
                    .saturating_add(left.offset)
                    > right.offset)
        }) {
            return Err(refusal(
                "the Q4_0 table shards are not one file, back to back",
            ));
        }
        Ok(())
    }

    /// The routed block of the shape this record determines.
    #[must_use]
    pub const fn moe_shape(&self) -> MoeShape {
        self.router.moe_shape()
    }

    /// **The block's bytes as metadata version 8 holds them**, the shard records included (what a
    /// model snapshot hashes).
    ///
    /// # Errors
    ///
    /// A shard record whose file name is too long to encode.
    pub fn to_bytes(&self) -> ExecutionArtifactResult<Vec<u8>> {
        let mut writer = Writer { bytes: Vec::new() };
        self.encode(&mut writer)?;
        Ok(writer.bytes)
    }

    /// **The fixed part of the block's bytes**: everything before the shard records' count (the
    /// part the golden `qwen4-exp-stream-v8.bin` pins).
    #[must_use]
    pub fn fixed_bytes(&self) -> Vec<u8> {
        let mut writer = Writer { bytes: Vec::new() };
        self.encode_fixed(&mut writer);
        writer.bytes
    }

    fn encode_fixed(&self, writer: &mut Writer) {
        self.router.encode(writer);
        for word in stream_words(&self.stream) {
            writer.u64(word);
        }
        // a stored member has no unit: six zero words, which no layout is
        for word in self.unit().map_or([0; UNIT_WORDS], StreamUnitLayout::words) {
            writer.u32(word);
        }
        writer.u32(self.table.order);
        writer.u32(self.table.heads_per_order);
        writer.u64(self.table.base);
        writer.u32(self.table.divisor);
        writer.u64(self.table.seed);
        writer.u32(self.table.parts);
        writer.u32(self.table.eos);
        for value in self
            .table
            .sizes
            .iter()
            .chain(&self.table.offsets)
            .chain(&self.table.multipliers)
        {
            writer.u64(*value);
        }
    }

    pub(super) fn encode(&self, writer: &mut Writer) -> ExecutionArtifactResult<()> {
        self.encode_fixed(writer);
        match &self.encoding {
            StreamEncoding::Converted { shards, .. } => {
                writer.u32(
                    u32::try_from(shards.len())
                        .map_err(|_| refusal("shard count exceeds limit"))?,
                );
                for shard in shards {
                    shard.encode(writer)?;
                }
            }
            // a stored member's form, then its table tensor's record
            StreamEncoding::Stored { form, table } => {
                writer.u32(form.code());
                table.encode(writer)?;
            }
        }
        Ok(())
    }

    pub(super) fn decode(reader: &mut Reader<'_>) -> ExecutionArtifactResult<Self> {
        let router = MoeMetadata::decode(reader)?;
        let mut words = [0_u64; STREAM_WORDS];
        for word in &mut words {
            *word = reader.u64()?;
        }
        let narrow = |value: u64| {
            usize::try_from(value).map_err(|_| refusal("a stream word does not fit target"))
        };
        let [
            branches,
            branch_rank,
            index_heads,
            index_kv_heads,
            index_head_dim,
            index_budget,
            index_block,
            table_layer,
            table_rows,
            table_width,
            table_heads,
            table_conv_kernel,
            table_conv_dilation,
            draft_layers,
        ] = words;
        let stream = StreamShape {
            branches: narrow(branches)?,
            branch_rank: narrow(branch_rank)?,
            index_heads: narrow(index_heads)?,
            index_kv_heads: narrow(index_kv_heads)?,
            index_head_dim: narrow(index_head_dim)?,
            index_budget: narrow(index_budget)?,
            index_block: narrow(index_block)?,
            table_layer: narrow(table_layer)?,
            table_rows: narrow(table_rows)?,
            table_width: narrow(table_width)?,
            table_heads: narrow(table_heads)?,
            table_conv_kernel: narrow(table_conv_kernel)?,
            table_conv_dilation: narrow(table_conv_dilation)?,
            draft_layers: narrow(draft_layers)?,
        };
        let mut unit = [0_u32; UNIT_WORDS];
        for word in &mut unit {
            *word = reader.u32()?;
        }
        let [
            unit_bytes,
            payload_bytes,
            tile_rows,
            tile_bytes,
            gate_up_bytes,
            down_bytes,
        ] = unit;
        let order = reader.u32()?;
        let heads_per_order = reader.u32()?;
        let base = reader.u64()?;
        let divisor = reader.u32()?;
        let seed = reader.u64()?;
        let parts = reader.u32()?;
        let eos = reader.u32()?;
        // The table's arrays are as long as the stream's heads and the order say; both are bounded
        // before anything is allocated.
        if stream.table_heads > 64 || order > 8 {
            return Err(refusal("the table's head or order count exceeds limit"));
        }
        let mut values = |count: usize| -> ExecutionArtifactResult<Vec<u64>> {
            let mut out = try_vec_with_capacity(count, "table constant allocation failed")?;
            for _ in 0..count {
                out.push(reader.u64()?);
            }
            Ok(out)
        };
        let sizes = values(stream.table_heads)?;
        let offsets = values(stream.table_heads)?;
        let multipliers = values(order as usize)?;
        let encoding = if unit == [0; UNIT_WORDS] {
            let form = StreamForm::of_code(reader.u32()?)
                .ok_or_else(|| refusal("the stream block names no registered form"))?;
            StreamEncoding::Stored {
                form,
                table: StreamTableTensor::decode(reader)?,
            }
        } else {
            let count = reader.u32()? as usize;
            if count > MAX_SHARD_RECORDS || count.saturating_mul(114) > reader.remaining() {
                return Err(refusal("shard record count is too large"));
            }
            let mut shards = try_vec_with_capacity(count, "shard record allocation failed")?;
            for _ in 0..count {
                shards.push(StreamTableShard::decode(reader)?);
            }
            StreamEncoding::Converted {
                unit: StreamUnitLayout {
                    unit_bytes,
                    payload_bytes,
                    tile_rows,
                    tile_bytes,
                    gate_up_bytes,
                    down_bytes,
                },
                shards,
            }
        };
        Ok(Self {
            router,
            stream,
            encoding,
            table: StreamTable {
                order,
                heads_per_order,
                base,
                divisor,
                seed,
                parts,
                eos,
                sizes,
                offsets,
                multipliers,
            },
        })
    }

    /// The block's encoded length.
    pub(super) fn encoded_len(&self, length: &mut usize) -> ExecutionArtifactResult<()> {
        checked_add(length, MoeMetadata::encoded_len())?;
        checked_add(length, STREAM_WORDS * 8 + UNIT_WORDS * 4)?;
        checked_add(length, 4 + 4 + 8 + 4 + 8 + 4 + 4)?;
        checked_add(
            length,
            (self.table.sizes.len() + self.table.offsets.len() + self.table.multipliers.len())
                .checked_mul(8)
                .ok_or_else(|| refusal("table constants length overflow"))?,
        )?;
        match &self.encoding {
            StreamEncoding::Converted { shards, .. } => {
                checked_add(length, 4)?;
                for shard in shards {
                    checked_add(length, shard.encoded_len()?)?;
                }
            }
            StreamEncoding::Stored { table, .. } => checked_add(length, 4 + table.encoded_len()?)?,
        }
        Ok(())
    }
}

/// What a source is: BF16 kept as stored, a dense MXFP4 matrix, or a tensor of expert units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceFamily {
    Bf16,
    DenseMxfp4,
    Units,
}

/// The name prefix of layer `ordinal`: `layers.L.` for a main layer, `mtp.layers.0.` for the MTP
/// layer (the record after the main layers).
fn layer_prefix(shape: &ModelShape, ordinal: u32) -> String {
    if (ordinal as usize) < shape.layers {
        format!("layers.{ordinal}.")
    } else {
        format!("mtp.layers.{}.", ordinal as usize - shape.layers)
    }
}

/// The suffix (after the layer's prefix) a role names.
fn role_suffix(role: u32) -> ExecutionArtifactResult<&'static str> {
    Ok(match role {
        61 => "attn_hyper_connection.block_inject_weight.weight",
        62 => "attn_hyper_connection.hc_norm.weight",
        63 => "attn_hyper_connection.input_mix_weight_down.weight",
        64 => "attn_hyper_connection.input_mix_weight_up.weight",
        65 => "mlp_hyper_connection.block_inject_weight.weight",
        66 => "mlp_hyper_connection.hc_norm.weight",
        67 => "mlp_hyper_connection.input_mix_weight_down.weight",
        68 => "mlp_hyper_connection.input_mix_weight_up.weight",
        EXPERT_UNITS_ROLE => "mlp.expert_units",
        SHARED_EXPERT_UNIT_ROLE => "mlp.shared_expert_unit",
        STREAM_ROUTER_ROLE => "mlp.gate.weight",
        SHARED_EXPERT_GATE_ROLE => "mlp.shared_expert_gate.weight",
        73 => "linear_attn.in_proj_qkv.weight",
        74 => "linear_attn.in_proj_z.weight",
        75 => "linear_attn.out_proj.weight",
        76 => "linear_attn.in_proj_a.weight",
        77 => "linear_attn.in_proj_b.weight",
        78 => "linear_attn.conv1d.weight",
        79 => "linear_attn.A_log",
        80 => "linear_attn.dt_bias",
        81 => "linear_attn.norm.weight",
        82 => "self_attn.q_proj.weight",
        83 => "self_attn.k_proj.weight",
        84 => "self_attn.v_proj.weight",
        85 => "self_attn.o_proj.weight",
        86 => "self_attn.q_norm.weight",
        87 => "self_attn.k_norm.weight",
        88 => "self_attn.indexer.index_qk_proj.weight",
        89 => "self_attn.indexer.q_layernorm.weight",
        90 => "self_attn.indexer.k_layernorm.weight",
        91 => "ple.key_proj.weight",
        92 => "ple.value_proj.weight",
        93 => "ple.conv1d.weight",
        94 => "ple.norm_conv.weight",
        95 => "ple.norm_key.weight",
        96 => "ple.norm_query.weight",
        _ => return Err(refusal("field role is not admitted under qwen4-exp")),
    })
}

/// The number of layer records: the main layers and the drafter's.
fn layer_records_count(shape: &ModelShape) -> ExecutionArtifactResult<u32> {
    let stream = shape
        .stream
        .as_ref()
        .ok_or_else(|| refusal("the shape carries no stream block"))?;
    u32::try_from(shape.layers + stream.draft_layers).map_err(|_| refusal("layers exceed limit"))
}

/// **The `layer_kind` and roles of layer record `ordinal`**, in ascending role order: both gated
/// residuals, the mixer's roles (sparse attention on every `full_attention_interval`-th main layer
/// and on the MTP layer, Gated DeltaNet elsewhere), the routed feed-forward, and the n-gram layer's
/// roles on the table layer.
fn layer_roles(shape: &ModelShape, ordinal: u32) -> ExecutionArtifactResult<(u32, Vec<u32>)> {
    let recurrence = shape
        .recurrence
        .as_ref()
        .ok_or_else(|| refusal("the shape carries no recurrence"))?;
    let stream = shape
        .stream
        .as_ref()
        .ok_or_else(|| refusal("the shape carries no stream block"))?;
    let main = (ordinal as usize) < shape.layers;
    let sparse = !main || recurrence.attends(ordinal as usize);
    let mut roles = Vec::with_capacity(32);
    roles.extend(ATTENTION_RESIDUAL_ROLES);
    roles.extend(FEED_FORWARD_RESIDUAL_ROLES);
    roles.extend([
        EXPERT_UNITS_ROLE,
        SHARED_EXPERT_UNIT_ROLE,
        STREAM_ROUTER_ROLE,
        SHARED_EXPERT_GATE_ROLE,
    ]);
    if sparse {
        roles.extend(SPARSE_ATTENTION_ROLES);
    } else {
        roles.extend(DELTA_NET_ROLES);
    }
    if main && ordinal as usize == stream.table_layer {
        roles.extend(NGRAM_LAYER_ROLES);
    }
    let kind = if sparse {
        ROUTED_SPARSE_ATTENTION_LAYER
    } else {
        ROUTED_RECURRENT_LAYER
    };
    Ok((kind, roles))
}

/// The names of the model's sources outside its layers.
const GLOBAL_SOURCES: [&str; 12] = [
    "embed_tokens.weight",
    "hyper_connection_mixer.hc_norm.weight",
    "hyper_connection_mixer.input_mix_weight_down.weight",
    "hyper_connection_mixer.input_mix_weight_up.weight",
    "lm_head.weight",
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
];

/// **Every source name the shape determines**, in byte order (the order the metadata holds them and
/// the constructor places them).
pub fn stream_source_names(shape: &ModelShape) -> ExecutionArtifactResult<Vec<String>> {
    let records = layer_records_count(shape)?;
    let mut names = Vec::with_capacity(records as usize * 27 + GLOBAL_SOURCES.len());
    for ordinal in 0..records {
        let (_, roles) = layer_roles(shape, ordinal)?;
        let prefix = layer_prefix(shape, ordinal);
        for role in roles {
            names.push(format!("{prefix}{}", role_suffix(role)?));
        }
    }
    names.extend(GLOBAL_SOURCES.iter().map(|name| (*name).to_owned()));
    names.sort_unstable_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    Ok(names)
}

/// **A source's dimensions (GGUF order, innermost first) and family**, as the shape determines them.
fn source_dimensions(
    shape: &ModelShape,
    name: &str,
) -> ExecutionArtifactResult<(Vec<u64>, SourceFamily)> {
    let wide = |value: usize| u64::try_from(value).map_err(|_| refusal("a width exceeds limit"));
    let recurrence = shape
        .recurrence
        .as_ref()
        .ok_or_else(|| refusal("the shape carries no recurrence"))?;
    let stream = shape
        .stream
        .as_ref()
        .ok_or_else(|| refusal("the shape carries no stream block"))?;
    let moe = shape
        .moe
        .as_ref()
        .ok_or_else(|| refusal("the shape carries no routed block"))?;
    let hidden = wide(shape.hidden)?;
    let branches = wide(stream.branches)?;
    let width = hidden
        .checked_mul(branches)
        .ok_or_else(|| refusal("the stream width overflows"))?;
    let rank = wide(stream.branch_rank)?;
    let vocabulary = wide(shape.vocabulary)?;
    let unit = StreamUnitLayout::of(hidden, wide(moe.expert_width)?)
        .ok_or_else(|| refusal("the expert unit has no layout"))?;
    let state = wide(recurrence.state)?;
    let key_heads = wide(recurrence.key_heads)?;
    let value_heads = wide(recurrence.value_heads)?;
    let qkv = (2 * key_heads + value_heads)
        .checked_mul(state)
        .ok_or_else(|| refusal("the recurrence width overflows"))?;
    let values = value_heads
        .checked_mul(state)
        .ok_or_else(|| refusal("the recurrence width overflows"))?;
    let head_dim = wide(shape.head_dim)?;
    let query = wide(shape.query_heads)?
        .checked_mul(head_dim)
        .ok_or_else(|| refusal("the query width overflows"))?;
    let kv = wide(shape.kv_elements)?;
    let index_dim = wide(stream.index_head_dim)?;
    let index = wide(stream.index_heads + stream.index_kv_heads)?
        .checked_mul(index_dim)
        .ok_or_else(|| refusal("the indexer width overflows"))?;
    let table_input = wide(stream.table_width)?
        .checked_mul(wide(stream.table_heads)?)
        .ok_or_else(|| refusal("the table width overflows"))?;
    type Dimensions = ExecutionArtifactResult<(Vec<u64>, SourceFamily)>;
    let bf16 = |dimensions: Vec<u64>| -> Dimensions { Ok((dimensions, SourceFamily::Bf16)) };
    let mxfp4 = |inputs: u64, outputs: u64| -> Dimensions {
        Ok((vec![inputs, outputs], SourceFamily::DenseMxfp4))
    };
    let mixer = |suffix: &str| -> Option<Dimensions> {
        Some(match suffix {
            "hc_norm.weight" => bf16(vec![width]),
            "input_mix_weight_down.weight" => bf16(vec![width, rank]),
            "input_mix_weight_up.weight" => bf16(vec![rank, width]),
            _ => return None,
        })
    };
    if let Some(suffix) = name
        .strip_prefix("hyper_connection_mixer.")
        .or_else(|| name.strip_prefix("mtp.hyper_connection_mixer."))
    {
        return mixer(suffix).unwrap_or_else(|| Err(refusal("a qwen4-exp source is unknown")));
    }
    match name {
        "embed_tokens.weight" | "lm_head.weight" => return bf16(vec![hidden, vocabulary]),
        "mtp.fc_embedding.weight" | "mtp.fc_hidden.weight" => return bf16(vec![hidden, hidden]),
        "mtp.pre_fc_norm_embedding.weight" => return bf16(vec![hidden]),
        "mtp.pre_fc_norm_hidden.weight" => return bf16(vec![width]),
        _ => {}
    }
    let records = layer_records_count(shape)?;
    let role = (0..records)
        .find_map(|ordinal| {
            let suffix = name.strip_prefix(&layer_prefix(shape, ordinal))?;
            let (_, roles) = layer_roles(shape, ordinal).ok()?;
            roles
                .into_iter()
                .find(|role| role_suffix(*role).is_ok_and(|candidate| candidate == suffix))
        })
        .ok_or_else(|| refusal("a qwen4-exp source name is not canonical"))?;
    match role {
        61 | 65 => bf16(vec![width, branches]),
        62 | 66 => bf16(vec![width]),
        63 | 67 => bf16(vec![width, rank]),
        64 | 68 => bf16(vec![rank, width]),
        EXPERT_UNITS_ROLE => Ok((
            vec![u64::from(unit.unit_bytes), wide(moe.expert_count)?],
            SourceFamily::Units,
        )),
        SHARED_EXPERT_UNIT_ROLE => Ok((
            vec![u64::from(unit.unit_bytes), wide(moe.shared_experts)?],
            SourceFamily::Units,
        )),
        STREAM_ROUTER_ROLE => bf16(vec![hidden, wide(moe.expert_count)?]),
        SHARED_EXPERT_GATE_ROLE => bf16(vec![hidden, 1]),
        73 => mxfp4(hidden, qkv),
        74 => mxfp4(hidden, values),
        75 => mxfp4(values, hidden),
        76 | 77 => bf16(vec![hidden, value_heads]),
        78 => bf16(vec![wide(recurrence.conv_kernel)?, 1, qkv]),
        79 | 80 => bf16(vec![value_heads]),
        81 => bf16(vec![state]),
        // The query projection is gated: the query and its gate, `2 · query` rows.
        82 => mxfp4(hidden, 2 * query),
        83 | 84 => mxfp4(hidden, kv),
        85 => mxfp4(query, hidden),
        86 | 87 => bf16(vec![head_dim]),
        88 => bf16(vec![hidden, index]),
        89 | 90 => bf16(vec![index_dim]),
        91 => bf16(vec![table_input, width]),
        92 => bf16(vec![table_input, hidden]),
        93 => bf16(vec![wide(stream.table_conv_kernel)?, 1, width]),
        94..=96 => bf16(vec![width]),
        _ => Err(refusal("field role is not admitted under qwen4-exp")),
    }
}

/// **Where a source lands, and its bytes in the file**: the expected record of one source, with
/// `destination_offset` left to the constructor.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Placement {
    source_encoding: u32,
    source_length: u64,
    rows: u32,
    columns: u32,
    groups: u32,
    group_shift: u32,
    block_bytes: u32,
    length: u64,
    destination_encoding: u32,
}

/// **The placement rule of each family** (ADR-0016 amendment of 2026-11-12): a BF16 tensor `[c,
/// r…]` is `r…` rows of `c` values as stored; a dense MXFP4 matrix `[in, out]` is ggml's `out · in /
/// 32` blocks re-laid into `out / 16` row groups of `in / 32` tiles; a unit tensor `[unit bytes,
/// units]` is that many units of the layout, each of `(2I + H) / 16` row groups.
fn placement(
    shape: &ModelShape,
    dimensions: &[u64],
    family: SourceFamily,
) -> ExecutionArtifactResult<Placement> {
    let narrow =
        |value: u64| u32::try_from(value).map_err(|_| refusal("a dimension exceeds limit"));
    let product = dimensions
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
        .filter(|product| *product > 0)
        .ok_or_else(|| refusal("a qwen4-exp tensor has no elements or overflows"))?;
    match (family, dimensions) {
        (SourceFamily::Bf16, [columns, ..]) => {
            let length = product
                .checked_mul(2)
                .ok_or_else(|| refusal("a tensor's length overflows"))?;
            Ok(Placement {
                source_encoding: STREAM_BF16_ENCODING,
                source_length: length,
                rows: narrow(product / columns)?,
                columns: narrow(*columns)?,
                groups: 0,
                group_shift: 0,
                block_bytes: 2,
                length,
                destination_encoding: STREAM_BF16_ENCODING,
            })
        }
        (SourceFamily::DenseMxfp4, [columns, rows]) => {
            if !columns.is_multiple_of(TILE_BLOCK_ELEMENTS) || !rows.is_multiple_of(TILE_ROW_GROUP)
            {
                return Err(refusal(
                    "a dense MXFP4 matrix is not whole blocks of whole tiles",
                ));
            }
            let length = (product / TILE_BLOCK_ELEMENTS)
                .checked_mul(MX_ROW_BLOCK_BYTES)
                .ok_or_else(|| refusal("a tensor's length overflows"))?;
            Ok(Placement {
                source_encoding: MXFP4_SOURCE,
                source_length: length,
                rows: narrow(*rows)?,
                columns: narrow(*columns)?,
                groups: narrow(rows / TILE_ROW_GROUP)?,
                group_shift: 4,
                block_bytes: MX_ROW_BLOCK_BYTES as u32,
                length,
                destination_encoding: MXFP4_RESIDENT,
            })
        }
        (SourceFamily::Units, [unit_bytes, units]) => {
            let moe = shape
                .moe
                .as_ref()
                .ok_or_else(|| refusal("the shape carries no routed block"))?;
            let layout = StreamUnitLayout::of(shape.hidden as u64, moe.expert_width as u64)
                .filter(|layout| u64::from(layout.unit_bytes) == *unit_bytes)
                .ok_or_else(|| refusal("a unit tensor's unit is not the layout's"))?;
            Ok(Placement {
                source_encoding: STREAM_UNIT_SOURCE,
                source_length: product,
                rows: narrow(*units)?,
                columns: narrow(*unit_bytes)?,
                groups: narrow(layout.row_groups(shape.hidden as u64, moe.expert_width as u64))?,
                group_shift: 4,
                block_bytes: MX_ROW_BLOCK_BYTES as u32,
                length: product,
                destination_encoding: MXFP4_RESIDENT,
            })
        }
        _ => Err(refusal("a qwen4-exp tensor has the wrong rank")),
    }
}

/// **The expected destination offset of every source** (in `sources` order, which is the
/// constructor's) and the layout: each source at the weights cursor rounded up to 4 KiB; the
/// constants span holds only the metadata, at its offset zero.
fn constructor_offsets(
    sources: &[ResidentMetadataSource],
) -> ExecutionArtifactResult<(Vec<u64>, ConstructorLayout)> {
    let mut offsets = Vec::with_capacity(sources.len());
    let mut cursor = 0_u64;
    for source in sources {
        offsets.push(cursor);
        cursor = align_up(
            cursor
                .checked_add(source.destination_length)
                .ok_or_else(|| refusal("weight cursor overflow"))?,
            STREAM_WEIGHT_ALIGNMENT,
        )?;
    }
    Ok((
        offsets,
        ConstructorLayout {
            weight_length: cursor,
            metadata_offset: 0,
        },
    ))
}

fn index_of(sources: &[ResidentMetadataSource], name: &str) -> ExecutionArtifactResult<u32> {
    sources
        .binary_search_by(|source| source.name.as_bytes().cmp(name.as_bytes()))
        .map_err(|_| refusal("a qwen4-exp source is missing"))
        .and_then(|index| u32::try_from(index).map_err(|_| refusal("source index")))
}

/// **The layer records**: one a main layer and one the MTP layer, each naming its sources by role
/// in ascending role order as planes (every source of this profile is in the weights span, so no
/// record names a constant).
fn layer_records(
    shape: &ModelShape,
    sources: &[ResidentMetadataSource],
) -> ExecutionArtifactResult<Vec<ResidentLayerMetadata>> {
    let records = layer_records_count(shape)?;
    let mut layers = Vec::with_capacity(records as usize);
    for ordinal in 0..records {
        let (layer_kind, roles) = layer_roles(shape, ordinal)?;
        let prefix = layer_prefix(shape, ordinal);
        let mut planes = Vec::with_capacity(roles.len());
        for role in roles {
            planes.push(ResidentPlaneReference {
                field_role: role,
                source_index: index_of(sources, &format!("{prefix}{}", role_suffix(role)?))?,
            });
        }
        layers.push(ResidentLayerMetadata {
            layer_ordinal: ordinal,
            layer_kind,
            planes,
            norms: Vec::new(),
        });
    }
    Ok(layers)
}

/// The two regions of a decoder: prefill and decode, each holding the recurrent state and the
/// cache of every layer record (state role 3, the hybrids').
fn regions(shape: &ModelShape) -> ExecutionArtifactResult<Vec<ResidentRegionMetadata>> {
    let layers = layer_records_count(shape)?;
    Ok((0..2)
        .map(|ordinal| ResidentRegionMetadata {
            region_ordinal: ordinal,
            region_kind: ordinal,
            state_role: 3,
            layer_start: 0,
            layer_count: layers,
        })
        .collect())
}

/// Whether the context's binding schema is the routed-stream one, hash included.
fn names_stream_binding(binding: &super::BindingSchemaExpectation) -> bool {
    binding.id == STREAM_BINDING_SCHEMA_ID
        && binding.version == STREAM_BINDING_SCHEMA_VERSION
        && binding.hash.domain().name() == "binding-schema"
        && binding.hash.domain().version() == 1
        && *binding.hash.digest() == STREAM_BINDING_SCHEMA_DIGEST
}

/// **The rows the profile body carries**, by destination code then source code (ADR-0016
/// amendment of 2026-11-12): BF16 as stored; the expert unit (`quark-unit/1` → `mxfp4-unit-r16`);
/// ggml's MXFP4 blocks re-laid into the same tile.
#[must_use]
pub fn stream_format_recipes() -> Vec<ResidentFormatRecipe> {
    let tile = |source_encoding: u32| ResidentFormatRecipe {
        source_encoding,
        destination_encoding: MXFP4_RESIDENT,
        block_elements: TILE_BLOCK_ELEMENTS as u32,
        block_bytes: MX_ROW_BLOCK_BYTES as u32,
        interleave_rows: TILE_ROW_GROUP as u32,
        row_padding_multiple: TILE_ROW_GROUP as u32,
        scale_prefix_bytes: 0,
        value_bytes: 16,
        padding_byte: 0,
        group_shift: 4,
    };
    vec![
        ResidentFormatRecipe {
            source_encoding: STREAM_BF16_ENCODING,
            destination_encoding: STREAM_BF16_ENCODING,
            block_elements: 1,
            block_bytes: 2,
            interleave_rows: 1,
            row_padding_multiple: 1,
            scale_prefix_bytes: 0,
            value_bytes: 2,
            padding_byte: 0,
            group_shift: 0,
        },
        tile(STREAM_UNIT_SOURCE),
        tile(MXFP4_SOURCE),
    ]
}

/// **Holds a routed-stream metadata section to the amendment** and answers the constructor layout.
pub(super) fn validate_structure(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    formats: &[ResidentFormatRecipe],
) -> ExecutionArtifactResult<ConstructorLayout> {
    let block = metadata
        .routed_stream
        .as_ref()
        .ok_or_else(|| refusal("a qwen4-exp manifest carries the stream block"))?;
    let shape = &metadata.shape;
    block.admit(shape)?;
    if metadata.metadata_version != 8
        || metadata.speech.is_some()
        || metadata.voice.is_some()
        || metadata.vision.is_some()
        || metadata.audio.is_some()
        || metadata.moe.is_some()
        || !metadata.attention_kinds.is_empty()
        || metadata.embedding_scale_bits != 1.0_f32.to_bits()
        || metadata.per_layer_input != 0
        || metadata.architecture_name != STREAM_ARCHITECTURE
        || metadata.schedule_class != STREAM_SCHEDULE_CLASS
        || formats
            != if block.is_stored() {
                stream_stored_format_recipes()
            } else {
                stream_format_recipes()
            }
            .as_slice()
        || shape.moe != Some(block.moe_shape())
        || shape.stream != Some(block.stream)
    {
        return Err(refusal("the qwen4-exp metadata header is not canonical"));
    }
    if !names_stream_binding(context.expected_binding_schema) {
        return Err(refusal(
            "a qwen4-exp manifest is bound to the decode-routed-stream binding schema",
        ));
    }
    if metadata.model_snapshot_hash != *context.expected_model_snapshot
        || context.manifest.is_some_and(|manifest| {
            manifest.profile != context.profile.descriptor()
                || manifest.schedule_class != STREAM_SCHEDULE_CLASS
        })
    {
        return Err(refusal("resident metadata identity is inconsistent"));
    }
    if let StreamEncoding::Stored { form, table } = &block.encoding {
        return validate_stored_sources(metadata, context, *form, table);
    }
    let names = stream_source_names(shape)?;
    if metadata.sources.len() != names.len() || metadata.sources.len() > MAX_SOURCES {
        return Err(refusal(
            "the qwen4-exp source count does not match its shape",
        ));
    }
    let (offsets, layout) = constructor_offsets(&metadata.sources)?;
    let mut ranges = Vec::with_capacity(names.len());
    for ((source, name), offset) in metadata.sources.iter().zip(&names).zip(offsets) {
        if &source.name != name {
            return Err(refusal("the qwen4-exp source name set is not canonical"));
        }
        let end = source
            .source_byte_offset
            .checked_add(source.source_byte_length)
            .filter(|end| *end <= context.admitted_source.length)
            .ok_or_else(|| refusal("source identity or bounds are invalid"))?;
        if source.source_artifact_hash != context.admitted_source.identity
            || source.source_content_hash.domain().name() != "tentaforge-model-source"
            || source.source_content_hash.domain().version() != SchemaId::SOURCE_DIGEST_VERSION
            || is_zero(source.source_content_hash.digest())
        {
            return Err(refusal("source identity or bounds are invalid"));
        }
        let (dimensions, family) = source_dimensions(shape, name)?;
        let expected = placement(shape, &dimensions, family)?;
        if source.source_dimensions != dimensions
            || source.source_encoding != expected.source_encoding
            || source.source_byte_length != expected.source_length
            || source.destination_encoding != expected.destination_encoding
            || source.destination_span != WEIGHTS_SPAN_KIND
            || source.destination_rows != expected.rows
            || source.destination_columns != expected.columns
            || source.destination_groups != expected.groups
            || source.destination_group_shift != expected.group_shift
            || source.destination_row_padding != 0
            || source.destination_block_bytes != expected.block_bytes
            || source.destination_alignment != STREAM_WEIGHT_ALIGNMENT
            || source.destination_length != expected.length
            || source.destination_offset != offset
        {
            return Err(refusal(
                "the qwen4-exp source encoding or layout is invalid",
            ));
        }
        ranges.push((source.source_byte_offset, end));
    }
    ranges.sort_unstable_by_key(|(offset, _)| *offset);
    if ranges
        .windows(2)
        .any(|pair| matches!(pair, [left, right] if left.1 > right.0))
    {
        return Err(refusal("source ranges overlap"));
    }
    if metadata.layers != layer_records(shape, &metadata.sources)? {
        return Err(refusal("the qwen4-exp layer records are not canonical"));
    }
    if metadata.head_source_index != index_of(&metadata.sources, "lm_head.weight")?
        || metadata.output_norm_source_index
            != index_of(&metadata.sources, "hyper_connection_mixer.hc_norm.weight")?
        || metadata.embedding_source_index != index_of(&metadata.sources, "embed_tokens.weight")?
        || metadata.regions != regions(shape)?
    {
        return Err(refusal("the qwen4-exp associations are not canonical"));
    }
    Ok(layout)
}

// ---- a member kept as stored (profile `qwen4-exp` version 3) ----------------------------------------

/// `F32`, kept as stored (a GGUF's norms, routers, `ssm_a`, `ssm_dt`).
pub const STREAM_GGUF_F32: u32 = 0;
/// `BF16`, kept as stored (a GGUF's gated residual maps, `ssm_beta_alpha` and n-gram convolution; a release's vectors,
/// its unquantized matrices and its affine matrices' scales and biases).
pub const STREAM_GGUF_BF16: u32 = STREAM_BF16_ENCODING;
/// `F16`, kept as stored.
pub const STREAM_GGUF_F16: u32 = 2;
/// ggml `Q4_K` (256 values in 144 bytes), kept as stored: the published `Q4_K_M` file's routed experts.
pub const STREAM_GGUF_Q4_K: u32 = 3;
/// ggml `Q6_K` (256 values in 210 bytes), kept as stored.
pub const STREAM_GGUF_Q6_K: u32 = 4;
/// ggml `Q8_0` (32 values in 34 bytes), kept as stored: attention, the GDN projections, the shared expert, the
/// embedding and the head.
pub const STREAM_GGUF_Q8_0: u32 = 9;
/// **An MLX affine matrix's code words** (code 184, ADR-0012's `mlx-affine` source), kept as stored, one 32-bit word a
/// block: its dimensions the stored words' (`[columns · bits / 32, rows…]`), its scales and biases two more sources
/// (`<base>.scales`, `<base>.biases`, `F32`, `BF16` or `F16`, `[columns / group, rows…]`) under the same rows. The
/// setting (bits, group) is the three shapes' against the columns the tensor list gives the role
/// (`StreamTensor::affine`); an engine re-lays the three into its own layout as they land.
pub const STREAM_MLX_AFFINE: u32 = tenta_core_types::encoding_code::MLX_AFFINE_SOURCE;

/// `(code, values a block, bytes a block)` of every encoding a stored member's source keeps as stored (an affine
/// matrix's codes a word a block).
const STORED_KEPT: [(u32, u64, u64); 7] = [
    (STREAM_GGUF_F32, 1, 4),
    (STREAM_GGUF_BF16, 1, 2),
    (STREAM_GGUF_F16, 1, 2),
    (STREAM_GGUF_Q4_K, 256, 144),
    (STREAM_GGUF_Q6_K, 256, 210),
    (STREAM_GGUF_Q8_0, 32, 34),
    (STREAM_MLX_AFFINE, 1, 4),
];

/// The tensors outside the blocks a stored member may carry as sources (the table's tensor is not a source); an affine
/// one's `.scales` and `.biases` beside it.
const STORED_GLOBAL_SOURCES: [&str; 6] = [
    "output.weight",
    "output_hc_down.weight",
    "output_hc_norm.weight",
    "output_hc_up.weight",
    "per_layer_token_embd.scale",
    "token_embd.weight",
];

/// The head, the final mixer's norm (the output norm's place) and the embedding of a stored member.
const STORED_HEAD: &str = "output.weight";
const STORED_OUTPUT_NORM: &str = "output_hc_norm.weight";
const STORED_EMBEDDING: &str = "token_embd.weight";

/// **The rows of profile `qwen4-exp` version 3** (ADR-0068 amendments of 2026-12-08, decision 2, and of 2026-12-09,
/// profile version 3): every encoding a llama.cpp `qwen4exp` file or an MLX release stores its tensors in, kept
/// row-major exactly as stored, byte for byte, one row an encoding (`F32`, `BF16`, `F16`, `Q4_K`, `Q6_K`, `Q8_0`, and an
/// MLX affine matrix's code words a word a block). The resident bytes are the file's; a backend reads each tensor in the
/// encoding the file chose, and refuses by name one whose product it does not compute.
#[must_use]
pub fn stream_stored_format_recipes() -> Vec<ResidentFormatRecipe> {
    STORED_KEPT
        .iter()
        .map(|(code, elements, bytes)| ResidentFormatRecipe {
            source_encoding: *code,
            destination_encoding: *code,
            block_elements: *elements as u32,
            block_bytes: *bytes as u32,
            interleave_rows: 1,
            row_padding_multiple: 1,
            scale_prefix_bytes: 0,
            value_bytes: *bytes as u32,
            padding_byte: 0,
            group_shift: 0,
        })
        .collect()
}

/// **Where a stored member's source lands**: a tensor `[c, r…]` of a kept encoding is `r…` rows of `c` values as stored
/// (whole blocks a row; an affine matrix's `c` its words a row), its bytes the file's.
fn stored_placement(dimensions: &[u64], encoding: u32) -> ExecutionArtifactResult<Placement> {
    let (_, elements, bytes) = STORED_KEPT
        .iter()
        .copied()
        .find(|(code, _, _)| *code == encoding)
        .ok_or_else(|| {
            refusal("a qwen4-exp stored source is in an encoding profile version 3 does not keep")
        })?;
    let narrow =
        |value: u64| u32::try_from(value).map_err(|_| refusal("a dimension exceeds limit"));
    let product = dimensions
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
        .filter(|product| *product > 0)
        .ok_or_else(|| refusal("a qwen4-exp tensor has no elements or overflows"))?;
    let [columns, ..] = dimensions else {
        return Err(refusal("a qwen4-exp tensor has no dimensions"));
    };
    if !columns.is_multiple_of(elements) {
        return Err(refusal(
            "a qwen4-exp stored source's rows are not whole blocks of its encoding",
        ));
    }
    let length = (product / elements)
        .checked_mul(bytes)
        .ok_or_else(|| refusal("a tensor's length overflows"))?;
    Ok(Placement {
        source_encoding: encoding,
        source_length: length,
        rows: narrow(product / columns)?,
        columns: narrow(*columns)?,
        groups: 0,
        group_shift: 0,
        block_bytes: bytes as u32,
        length,
        destination_encoding: encoding,
    })
}

/// **Whether `name` is a source a stored member of `shape` may carry**: one of the globals (or an affine global's
/// `.scales` or `.biases`), or `blk.<n>.<suffix>` of a block the shape holds (a decoder layer or a prediction block).
/// Which tensor each block holds, and its dimensions, is the format crate's one reading of the family's grammar
/// (`tenta_model_formats::read_qwen4exp`), which recognised the file before its metadata was placed; the codec holds
/// the structure that reading leaves.
fn stored_name_admitted(shape: &ModelShape, name: &str) -> bool {
    let global = name
        .strip_suffix(".scales")
        .or_else(|| name.strip_suffix(".biases"))
        .map_or_else(|| name.to_owned(), |base| format!("{base}.weight"));
    if STORED_GLOBAL_SOURCES.contains(&global.as_str()) {
        return true;
    }
    let blocks = shape.layers
        + shape
            .stream
            .as_ref()
            .map_or(0, |stream| stream.draft_layers);
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(digits, suffix)| {
            !suffix.is_empty()
                && !digits.is_empty()
                && digits.len() <= 4
                && digits.bytes().all(|byte| byte.is_ascii_digit())
                && (digits == "0" || !digits.starts_with('0'))
                && digits.parse::<usize>().is_ok_and(|block| block < blocks)
        })
}

/// **Whether `words` code words a row over `groups` scales a row name an MLX setting** (bits and a group among MLX's
/// own, `words · 32 = groups · group · bits`). Which one is the tensor list's to say, from the role's columns.
fn names_an_affine_setting(words: u64, groups: u64) -> bool {
    groups > 0
        && (words * 32).is_multiple_of(groups)
        && crate::AFFINE_BITS.iter().any(|bits| {
            crate::AFFINE_GROUPS
                .iter()
                .any(|group| u64::from(*bits) * *group as u64 == words * 32 / groups)
        })
}

/// **Holds a stored member's affine records to their structure**: under llama.cpp's form none; under the checkpoint's,
/// every affine matrix's code words (`<base>.weight`, [`STREAM_MLX_AFFINE`]) have their `<base>.scales` and
/// `<base>.biases`, of one float type (`F32`, `BF16` or `F16`) and one shape, the codes' rows, and as many scales a row
/// as one MLX setting gives the words; and every `.scales` or `.biases` source is such a matrix's.
fn admit_affine_records(
    form: StreamForm,
    sources: &[ResidentMetadataSource],
) -> ExecutionArtifactResult<()> {
    let find = |name: &str| sources.iter().find(|source| source.name == name);
    for source in sources {
        if let Some(base) = source
            .name
            .strip_suffix(".scales")
            .or_else(|| source.name.strip_suffix(".biases"))
            && find(&format!("{base}.weight"))
                .is_none_or(|codes| codes.source_encoding != STREAM_MLX_AFFINE)
        {
            return Err(refusal(&format!(
                "{} is no MLX affine matrix's scales or biases",
                source.name
            )));
        }
        if source.source_encoding != STREAM_MLX_AFFINE {
            continue;
        }
        if form != StreamForm::Checkpoint {
            return Err(refusal(&format!(
                "{} is an MLX affine matrix's code words; a llama.cpp qwen4exp file keeps none",
                source.name
            )));
        }
        let (scales, biases) = super::affine_sidecar_names(&source.name)
            .ok_or_else(|| refusal(&format!("{} is no affine matrix's codes", source.name)))?;
        let whole = match (
            find(&scales),
            find(&biases),
            source.source_dimensions.split_first(),
        ) {
            (Some(scales), Some(biases), Some((words, rows))) => {
                scales.source_encoding == biases.source_encoding
                    && matches!(
                        scales.source_encoding,
                        STREAM_GGUF_F32 | STREAM_GGUF_BF16 | STREAM_GGUF_F16
                    )
                    && scales.source_dimensions == biases.source_dimensions
                    && scales
                        .source_dimensions
                        .split_first()
                        .is_some_and(|(groups, scale_rows)| {
                            scale_rows == rows && names_an_affine_setting(*words, *groups)
                        })
            }
            _ => false,
        };
        if !whole {
            return Err(refusal(&format!(
                "{} lacks its scales and biases of one float type and one shape naming an MLX setting",
                source.name
            )));
        }
    }
    Ok(())
}

/// **Holds a stored member's sources to profile version 3**: sources in byte order of their names, each a name the shape
/// admits in a kept encoding with the file's bytes, placed at the weights cursor; its affine records whole
/// ([`admit_affine_records`]); none of them the table's tensor, whose rows lie inside the file and outside every source;
/// no layer records (the sources are found by name, as Gemma 4's are); the head, the final mixer's norm and the
/// embedding by their names; the two decoder regions.
fn validate_stored_sources(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    form: StreamForm,
    table: &StreamTableTensor,
) -> ExecutionArtifactResult<ConstructorLayout> {
    let shape = &metadata.shape;
    if metadata.sources.is_empty() || metadata.sources.len() > MAX_SOURCES {
        return Err(refusal("the qwen4-exp source count is out of bounds"));
    }
    if metadata
        .sources
        .windows(2)
        .any(|pair| matches!(pair, [left, right] if left.name.as_bytes() >= right.name.as_bytes()))
    {
        return Err(refusal(
            "the qwen4-exp stored sources are not in byte order of their names, once each",
        ));
    }
    admit_affine_records(form, &metadata.sources)?;
    let (offsets, layout) = constructor_offsets(&metadata.sources)?;
    let table_spans = table.spans();
    if table_spans
        .iter()
        .any(|(_, end)| *end > context.admitted_source.length)
    {
        return Err(refusal("the n-gram table lies past the admitted file"));
    }
    let mut ranges = Vec::with_capacity(metadata.sources.len() + table_spans.len());
    ranges.extend(table_spans);
    for (source, offset) in metadata.sources.iter().zip(offsets) {
        if source.name == table.name || !stored_name_admitted(shape, &source.name) {
            return Err(refusal(&format!(
                "{} is not a source a qwen4-exp stored member carries",
                source.name
            )));
        }
        let end = source
            .source_byte_offset
            .checked_add(source.source_byte_length)
            .filter(|end| *end <= context.admitted_source.length)
            .ok_or_else(|| refusal("source identity or bounds are invalid"))?;
        if source.source_artifact_hash != context.admitted_source.identity
            || source.source_content_hash.domain().name() != "tentaforge-model-source"
            || source.source_content_hash.domain().version() != SchemaId::SOURCE_DIGEST_VERSION
            || is_zero(source.source_content_hash.digest())
        {
            return Err(refusal("source identity or bounds are invalid"));
        }
        let expected = stored_placement(&source.source_dimensions, source.source_encoding)?;
        if source.source_byte_length != expected.source_length
            || source.destination_encoding != expected.destination_encoding
            || source.destination_span != WEIGHTS_SPAN_KIND
            || source.destination_rows != expected.rows
            || source.destination_columns != expected.columns
            || source.destination_groups != expected.groups
            || source.destination_group_shift != expected.group_shift
            || source.destination_row_padding != 0
            || source.destination_block_bytes != expected.block_bytes
            || source.destination_alignment != STREAM_WEIGHT_ALIGNMENT
            || source.destination_length != expected.length
            || source.destination_offset != offset
        {
            return Err(refusal(&format!(
                "the qwen4-exp stored source {} is not kept as stored",
                source.name
            )));
        }
        ranges.push((source.source_byte_offset, end));
    }
    ranges.sort_unstable_by_key(|(offset, _)| *offset);
    if ranges
        .windows(2)
        .any(|pair| matches!(pair, [left, right] if left.1 > right.0))
    {
        return Err(refusal("source ranges overlap"));
    }
    if !metadata.layers.is_empty()
        || metadata.head_source_index != index_of(&metadata.sources, STORED_HEAD)?
        || metadata.output_norm_source_index != index_of(&metadata.sources, STORED_OUTPUT_NORM)?
        || metadata.embedding_source_index != index_of(&metadata.sources, STORED_EMBEDDING)?
        || metadata.regions != regions(shape)?
    {
        return Err(refusal("the qwen4-exp associations are not canonical"));
    }
    Ok(layout)
}

/// **The resident metadata of a member kept as stored** (profile `qwen4-exp` version 3): `block` a stored member's
/// ([`StreamMetadata::of_stored`]), `spans` every tensor of the file but the table's, each kept in the encoding the file
/// stores it in and placed in byte order of the names at the weights cursor. The result still passes through
/// [`ResidentMetadata::encode`], which checks every rule again.
///
/// # Errors
///
/// A block that is not a stored member's of `shape`, the table among the spans, a name twice, a span whose encoding
/// the profile does not keep or whose bytes are not its dimensions', or an affine record that is not whole.
pub fn stream_stored_resident_metadata(
    block: StreamMetadata,
    shape: ModelShape,
    model_snapshot_hash: ContentHash,
    source_artifact_hash: &ContentHash,
    spans: &[StreamSourceSpan],
) -> ExecutionArtifactResult<ResidentMetadata> {
    block.admit(&shape)?;
    let form = block
        .form()
        .filter(|_| shape.moe == Some(block.moe_shape()) && shape.stream == Some(block.stream))
        .ok_or_else(|| refusal("the block is not a qwen4-exp stored member's of the shape"))?;
    let mut ordered: Vec<&StreamSourceSpan> = spans.iter().collect();
    ordered.sort_unstable_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
    let mut sources = Vec::with_capacity(ordered.len());
    for (at, span) in ordered.iter().enumerate() {
        if at
            .checked_sub(1)
            .and_then(|before| ordered.get(before))
            .is_some_and(|before| before.name == span.name)
        {
            return Err(refusal(&format!("{} is named twice", span.name)));
        }
        if block
            .table_tensor()
            .is_some_and(|table| table.name == span.name)
            || !stored_name_admitted(&shape, &span.name)
        {
            return Err(refusal(&format!(
                "{} is not a source a qwen4-exp stored member carries",
                span.name
            )));
        }
        let placed = stored_placement(&span.dimensions, span.encoding)?;
        if span.length != placed.source_length {
            return Err(refusal(&format!(
                "{}'s payload is not its dimensions' bytes in its encoding",
                span.name
            )));
        }
        sources.push(ResidentMetadataSource {
            name: span.name.clone(),
            source_artifact_hash: source_artifact_hash.clone(),
            source_byte_offset: span.offset,
            source_byte_length: span.length,
            source_dimensions: span.dimensions.clone(),
            source_encoding: span.encoding,
            source_content_hash: span.content_hash.clone(),
            destination_span: WEIGHTS_SPAN_KIND,
            destination_offset: 0,
            destination_length: placed.length,
            destination_rows: placed.rows,
            destination_columns: placed.columns,
            destination_groups: placed.groups,
            destination_encoding: placed.destination_encoding,
            destination_group_shift: placed.group_shift,
            destination_row_padding: 0,
            destination_block_bytes: placed.block_bytes,
            destination_alignment: STREAM_WEIGHT_ALIGNMENT,
        });
    }
    admit_affine_records(form, &sources)?;
    let (offsets, _) = constructor_offsets(&sources)?;
    for (source, offset) in sources.iter_mut().zip(offsets) {
        source.destination_offset = offset;
    }
    Ok(ResidentMetadata {
        metadata_version: 8,
        model_snapshot_hash,
        architecture_name: STREAM_ARCHITECTURE.to_owned(),
        attention_kinds: Vec::new(),
        embedding_scale_bits: 1.0_f32.to_bits(),
        per_layer_input: 0,
        speech: None,
        voice: None,
        vision: None,
        audio: None,
        moe: None,
        routed_stream: Some(block),
        post_norm: None,
        gemma4: None,
        vox: None,
        nemochonk: None,
        muse_glimmer: None,
        head_source_index: index_of(&sources, STORED_HEAD)?,
        output_norm_source_index: index_of(&sources, STORED_OUTPUT_NORM)?,
        embedding_source_index: index_of(&sources, STORED_EMBEDDING)?,
        regions: regions(&shape)?,
        shape,
        sources,
        layers: Vec::new(),
        schedule_class: STREAM_SCHEDULE_CLASS,
    })
}

/// **One tensor as the file holds it**: its name, where its payload is, its dimensions (GGUF order)
/// and source encoding, and the `tentaforge-model-source`/1 hash of its payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamSourceSpan {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub dimensions: Vec<u64>,
    pub encoding: u32,
    pub content_hash: ContentHash,
}

/// **The resident metadata of a routed-stream file**: every tensor of `spans` held to the names,
/// dimensions and encodings the shape determines, placed in constructor order. The result still
/// passes through [`ResidentMetadata::encode`], which checks every rule again.
pub fn stream_resident_metadata(
    block: StreamMetadata,
    shape: ModelShape,
    model_snapshot_hash: ContentHash,
    source_artifact_hash: &ContentHash,
    spans: &[StreamSourceSpan],
) -> ExecutionArtifactResult<ResidentMetadata> {
    block.admit(&shape)?;
    if shape.moe != Some(block.moe_shape()) || shape.stream != Some(block.stream) {
        return Err(refusal("the shape is not one qwen4-exp admits"));
    }
    let names = stream_source_names(&shape)?;
    if spans.len() != names.len() {
        return Err(refusal(
            "the file's tensors are not the set the qwen4-exp shape names",
        ));
    }
    let mut sources = Vec::with_capacity(names.len());
    for name in &names {
        let span = spans
            .iter()
            .find(|span| &span.name == name)
            .ok_or_else(|| refusal("the file lacks a tensor the qwen4-exp shape names"))?;
        let (dimensions, family) = source_dimensions(&shape, name)?;
        if span.dimensions != dimensions {
            return Err(refusal("a qwen4-exp tensor is not the shape's dimensions"));
        }
        let placed = placement(&shape, &dimensions, family)?;
        if span.encoding != placed.source_encoding || span.length != placed.source_length {
            return Err(refusal(
                "a qwen4-exp tensor's encoding or payload is not its family's",
            ));
        }
        sources.push(ResidentMetadataSource {
            name: name.clone(),
            source_artifact_hash: source_artifact_hash.clone(),
            source_byte_offset: span.offset,
            source_byte_length: span.length,
            source_dimensions: dimensions,
            source_encoding: span.encoding,
            source_content_hash: span.content_hash.clone(),
            destination_span: WEIGHTS_SPAN_KIND,
            destination_offset: 0,
            destination_length: placed.length,
            destination_rows: placed.rows,
            destination_columns: placed.columns,
            destination_groups: placed.groups,
            destination_encoding: placed.destination_encoding,
            destination_group_shift: placed.group_shift,
            destination_row_padding: 0,
            destination_block_bytes: placed.block_bytes,
            destination_alignment: STREAM_WEIGHT_ALIGNMENT,
        });
    }
    let (offsets, _) = constructor_offsets(&sources)?;
    for (source, offset) in sources.iter_mut().zip(offsets) {
        source.destination_offset = offset;
    }
    let layers = layer_records(&shape, &sources)?;
    Ok(ResidentMetadata {
        metadata_version: 8,
        model_snapshot_hash,
        architecture_name: STREAM_ARCHITECTURE.to_owned(),
        shape,
        attention_kinds: Vec::new(),
        embedding_scale_bits: 1.0_f32.to_bits(),
        per_layer_input: 0,
        speech: None,
        voice: None,
        vision: None,
        audio: None,
        moe: None,
        routed_stream: Some(block),
        post_norm: None,
        gemma4: None,
        vox: None,
        nemochonk: None,
        muse_glimmer: None,
        head_source_index: index_of(&sources, "lm_head.weight")?,
        output_norm_source_index: index_of(&sources, "hyper_connection_mixer.hc_norm.weight")?,
        embedding_source_index: index_of(&sources, "embed_tokens.weight")?,
        sources,
        layers,
        schedule_class: STREAM_SCHEDULE_CLASS,
        regions: regions(&shape)?,
    })
}

/// **The weights arena's length** for metadata [`stream_resident_metadata`] laid out (the
/// metadata section is at offset zero of the constants span).
pub fn stream_layout(metadata: &ResidentMetadata) -> ExecutionArtifactResult<u64> {
    Ok(constructor_offsets(&metadata.sources)?.1.weight_length)
}

/// **The finalized manifest of routed-stream metadata**: the two spans, one tensor a source
/// (`leaves` in source order, each the `TREE_CHUNK_BYTES` leaves of the source's **resident** bytes,
/// the expert units and dense MXFP4 matrices re-laid), the metadata section, and the two decoder
/// regions, under the `decode-routed-stream` binding schema and schedule class 5.
pub fn stream_manifest(
    metadata: &ResidentMetadata,
    metadata_bytes: &[u8],
    profile: &crate::ResidentProfile,
    binding: &super::BindingSchemaExpectation,
    leaves: Vec<Vec<crate::ChunkDigest>>,
) -> ExecutionArtifactResult<crate::ExecutionManifest> {
    use crate::{ManifestTensorDescriptor, RegionDescriptor, SectionDescriptor, SpanDescriptor};
    use sha2::{Digest, Sha256};
    use tenta_core_types::SchemaId;
    let derived = |name: &str, version: u32| -> ExecutionArtifactResult<ContentHash> {
        Ok(ContentHash::new(
            SchemaId::new(name, version).map_err(|_| refusal("a manifest schema is invalid"))?,
            [0; 32],
        ))
    };
    if !names_stream_binding(binding) {
        return Err(refusal(
            "a qwen4-exp manifest is bound to the decode-routed-stream binding schema",
        ));
    }
    let weight_length = stream_layout(metadata)?;
    if leaves.len() != metadata.sources.len() {
        return Err(refusal("a source has no destination leaves"));
    }
    let metadata_length =
        u64::try_from(metadata_bytes.len()).map_err(|_| refusal("metadata length"))?;
    let spans = vec![
        SpanDescriptor {
            ordinal: 0,
            kind: WEIGHTS_SPAN_KIND,
            arena_offset: 0,
            length: weight_length,
            alignment: STREAM_WEIGHT_ALIGNMENT,
            hash: derived("tentaforge-model-span", 2)?,
        },
        SpanDescriptor {
            ordinal: 1,
            kind: CONSTANTS_SPAN_KIND,
            arena_offset: align_up(weight_length, 256)?,
            length: metadata_length,
            alignment: 256,
            hash: derived("tentaforge-model-span", 2)?,
        },
    ];
    // a release's tensors come from its safetensors shards, a GGUF member's and a converted artifact's from a GGUF
    let provenance = match metadata
        .routed_stream
        .as_ref()
        .and_then(StreamMetadata::form)
    {
        Some(StreamForm::Checkpoint) => "safetensors",
        _ => "gguf",
    };
    let mut tensors = Vec::with_capacity(metadata.sources.len());
    for (source, chunks) in metadata.sources.iter().zip(leaves) {
        tensors.push(ManifestTensorDescriptor {
            // an `F32` source is a constant, as in every manifest (a GGUF member's norms; Flash-Next has none)
            role: u32::from(source.source_encoding == STREAM_GGUF_F32),
            name: source.name.clone(),
            dimensions: source.source_dimensions.clone(),
            encoding: source.destination_encoding,
            span: source.destination_span,
            offset: source.destination_offset,
            length: source.destination_length,
            alignment: source.destination_alignment,
            chunks,
            hash: derived("tentaforge-model-tensor", 2)?,
            provenance: provenance.to_owned(),
        });
    }
    let metadata_hash = ContentHash::new(
        SchemaId::new("tentaforge-model-section", 1)
            .map_err(|_| refusal("metadata section schema is invalid"))?,
        Sha256::digest(metadata_bytes).into(),
    );
    let regions = (0..2)
        .map(|ordinal| RegionDescriptor {
            ordinal,
            kind: ordinal,
            section_start: 0,
            section_count: 1,
            state_role: 3,
            hash: metadata.model_snapshot_hash.clone(),
        })
        .collect();
    crate::ExecutionManifest {
        profile: profile.descriptor(),
        model_snapshot_hash: metadata.model_snapshot_hash.clone(),
        binding_schema_id: binding.id.clone(),
        binding_schema_version: binding.version,
        binding_schema_hash: binding.hash.clone(),
        schedule_class: STREAM_SCHEDULE_CLASS,
        schedule_hash: metadata_hash.clone(),
        spans,
        tensors,
        sections: vec![SectionDescriptor {
            kind: super::METADATA_SECTION_KIND,
            span: 1,
            offset: 0,
            length: metadata_length,
            alignment: 8,
            hash: metadata_hash,
        }],
        regions,
    }
    .with_derived_hashes()
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod tests;
