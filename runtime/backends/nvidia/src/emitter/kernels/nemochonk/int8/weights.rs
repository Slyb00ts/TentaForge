// =============================================================================
// File: weights.rs
// Description: How the rows of each encoding lie in the file, as the INT8 tile copies them stage by stage.
// Example: let bytes = Int8Weights::Q6K.stride(3072)?;
// =============================================================================

//! A stage is what one loop turn multiplies. It is the smallest whole part of a row, a unit, or half of one: a `Q6_K`
//! unit is so long that two of its halves with the codes of 128 tokens would pass a block's shared memory. The fields of
//! a half lie apart in the unit, so each is copied by itself.

use super::{Int8Out, SPAN};
use crate::kernel::Target;

/// How the file stores a matrix that the INT8 programs read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Int8Weights {
    Q8_0,
    Mxfp4,
    /// The same numbers turned by columns ([`columns`](super::columns)).
    Mxfp4Columns,
    /// The same numbers in the tiles of a tensor group's chain ([`tiles`](super::tiles)).
    Mxfp4Tiles,
    /// A `Q8_0` matrix's copy with one scale for 128 columns ([`spans`](super::spans)).
    Spans,
    /// A `Q8_0` matrix in the order that the lanes of a warp take it ([`threads`](super::threads)).
    Threads,
    Q6K,
    Q5K,
    Q4K,
    Iq4Xs,
    Iq3S,
    Iq3Xxs,
    Iq2S,
    Iq2Xs,
    Iq2Xxs,
    Iq1S,
}

/// Bytes of a stage that follow each other in the file.
pub(super) struct StageBytes {
    /// Their place in the unit, for its first stage and for its second.
    pub(super) at: [u32; 2],
    pub(super) bytes: u32,
}

/// A field that is the whole unit.
const fn whole(bytes: u32) -> StageBytes {
    StageBytes { at: [0; 2], bytes }
}

const Q8_0: [StageBytes; 1] = [whole(136)];
const MXFP4: [StageBytes; 1] = [whole(68)];
/// The codes of 128 columns, then the unit's scales.
const SPANS: [StageBytes; 2] = [
    StageBytes {
        at: [0, 128],
        bytes: 128,
    },
    StageBytes {
        at: [256; 2],
        bytes: 16,
    },
];
const IQ3_S: [StageBytes; 1] = [whole(110)];
const IQ3_XXS: [StageBytes; 1] = [whole(98)];
const IQ2_S: [StageBytes; 1] = [whole(82)];
const IQ2_XS: [StageBytes; 1] = [whole(74)];
const IQ2_XXS: [StageBytes; 1] = [whole(66)];
const IQ1_S: [StageBytes; 1] = [whole(50)];
/// The unit's factors, scales and minimums, then the nibbles of 128 columns.
const Q4_K: [StageBytes; 2] = [
    whole(16),
    StageBytes {
        at: [16, 80],
        bytes: 64,
    },
];
/// The same with the fifth bits of all 256 columns before the nibbles.
const Q5_K: [StageBytes; 3] = [
    whole(16),
    StageBytes {
        at: [16; 2],
        bytes: 32,
    },
    StageBytes {
        at: [48, 112],
        bytes: 64,
    },
];
/// The unit's factor and scales, then the picks of 128 columns.
const IQ4_XS: [StageBytes; 2] = [
    whole(8),
    StageBytes {
        at: [8, 72],
        bytes: 64,
    },
];
/// The low nibbles of 128 columns, their top bits, and the unit's sixteen scales with its factor.
const Q6_K: [StageBytes; 3] = [
    StageBytes {
        at: [0, 64],
        bytes: 64,
    },
    StageBytes {
        at: [128, 160],
        bytes: 32,
    },
    StageBytes {
        at: [192; 2],
        bytes: 18,
    },
];

impl Int8Weights {
    /// The weights that ggml numbers `code`.
    #[must_use]
    pub const fn of(code: u32) -> Option<Self> {
        match code {
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            16 => Some(Self::Iq2Xxs),
            17 => Some(Self::Iq2Xs),
            18 => Some(Self::Iq3Xxs),
            19 => Some(Self::Iq1S),
            21 => Some(Self::Iq3S),
            22 => Some(Self::Iq2S),
            23 => Some(Self::Iq4Xs),
            39 => Some(Self::Mxfp4),
            _ => None,
        }
    }

    /// Most eights of tokens of a dense tile that stores `out`. Beside the sums of a wider one a lane has no registers for
    /// what it reads of a stage, and no program may spill. The grid of `IQ1_S` leaves no shared memory for one, nor does any
    /// grid beside the [`SPAN`] rows that are activated together. The widest is the fastest as the GB10 ran it.
    #[must_use]
    pub const fn widest(self, target: Target, out: Int8Out) -> u32 {
        match (self, target) {
            (Self::Q8_0 | Self::Spans, Target::Sm121a) => 24,
            (Self::Q5K | Self::Q4K | Self::Iq1S, _) | (Self::Q6K | Self::Iq2S, Target::Sm121a) => 8,
            _ if self.tabled() && matches!(out, Int8Out::Activated) => 8,
            _ => 16,
        }
    }

    /// Eights of tokens of a tile of picked matrices, over a prompt's rows of codes. A wide pass has some 200 tokens an expert,
    /// so twice the tokens are fewer reads of each, and the GB10 has the registers and, in dynamic shared memory, the room
    /// for the ones that a GGUF of MXFP4 experts asks for.
    #[must_use]
    pub const fn picked(self, target: Target) -> u32 {
        match (self, target) {
            (Self::Mxfp4 | Self::Mxfp4Columns, Target::Sm121a) => 16,
            _ => 8,
        }
    }

    /// Whether a tile of so many eights may load a stage ahead of its product. A lane of the copy's 128 tokens has no
    /// registers left for one (measured: it spills 32 bytes on sm_121a). Over [`Self::Threads`] the stage goes to registers, and a
    /// second one takes 1 to 3 us a launch longer (measured on sm_86).
    #[must_use]
    pub const fn loads_ahead(self, tiles: u32) -> bool {
        !matches!((self, tiles), (Self::Spans, 16) | (Self::Threads, _))
    }

    /// Columns and bytes of a unit. Four blocks of 32 columns are whole words, a super-block is only whole halfwords.
    pub(super) const fn unit(self) -> [u32; 2] {
        match self {
            Self::Q8_0 | Self::Threads => [128, 136],
            Self::Mxfp4 | Self::Mxfp4Columns | Self::Mxfp4Tiles => [128, 68],
            Self::Spans => [256, super::spans::UNIT],
            Self::Q6K => [256, 210],
            Self::Q5K => [256, 176],
            Self::Q4K => [256, 144],
            Self::Iq4Xs => [256, 136],
            Self::Iq3S => [256, 110],
            Self::Iq3Xxs => [256, 98],
            Self::Iq2S => [256, 82],
            Self::Iq2Xs => [256, 74],
            Self::Iq2Xxs => [256, 66],
            Self::Iq1S => [256, 50],
        }
    }

    /// The least power of two that every unit of a row starts at.
    const fn align(self) -> u32 {
        self.unit()[1].isolate_lowest_one()
    }

    /// Columns of a stage.
    pub(super) const fn stage(self) -> u32 {
        match self {
            Self::Q8_0
            | Self::Mxfp4
            | Self::Mxfp4Columns
            | Self::Mxfp4Tiles
            | Self::Spans
            | Self::Threads
            | Self::Q6K
            | Self::Q5K
            | Self::Q4K
            | Self::Iq4Xs => SPAN,
            _ => 2 * SPAN,
        }
    }

    /// Whether a stage is the four blocks of a span, each under one scale and with no minimum.
    pub(super) const fn stage_is_a_span(self) -> bool {
        matches!(
            self,
            Self::Q8_0
                | Self::Mxfp4
                | Self::Mxfp4Columns
                | Self::Mxfp4Tiles
                | Self::Spans
                | Self::Threads
        )
    }

    /// Whether a unit is two stages.
    pub(super) const fn halved(self) -> bool {
        self.unit()[0] > self.stage()
    }

    pub(super) const fn fields(self) -> &'static [StageBytes] {
        match self {
            Self::Q8_0 => &Q8_0,
            Self::Mxfp4 => &MXFP4,
            Self::Mxfp4Columns | Self::Mxfp4Tiles | Self::Threads => &[],
            Self::Spans => &SPANS,
            Self::Q6K => &Q6_K,
            Self::Q5K => &Q5_K,
            Self::Q4K => &Q4_K,
            Self::Iq4Xs => &IQ4_XS,
            Self::Iq3S => &IQ3_S,
            Self::Iq3Xxs => &IQ3_XXS,
            Self::Iq2S => &IQ2_S,
            Self::Iq2Xs => &IQ2_XS,
            Self::Iq2Xxs => &IQ2_XXS,
            Self::Iq1S => &IQ1_S,
        }
    }

    /// Bytes from a field of one stage to that of the next, behind a unit's first stage and behind its second.
    pub(super) const fn steps(self, field: &StageBytes) -> [u32; 2] {
        let bytes = self.unit()[1];
        if self.halved() {
            let half = field.at[1] - field.at[0];
            [half, bytes - half]
        } else {
            [bytes; 2]
        }
    }

    /// The 16-byte pieces that hold a field wherever it starts.
    pub(super) const fn pieces(self, field: &StageBytes) -> u32 {
        (field.bytes + 16 - self.align()).div_ceil(16)
    }

    /// Bytes between two rows of a stage in shared memory. Those that a grid is looked up for are read a byte or two at a
    /// time, by all lanes of a warp together, so their rows lie an odd number of pieces apart: then eight rows begin in eight
    /// different places of a line of the memory, and no read waits for another's bank.
    pub(super) const fn pitch(self) -> u32 {
        if matches!(self, Self::Mxfp4Columns) {
            return super::columns::PITCH;
        }
        if matches!(self, Self::Mxfp4Tiles) {
            return super::tiles::PITCH;
        }
        let (fields, mut i, mut pieces) = (self.fields(), 0, 0);
        while i < fields.len() {
            pieces += self.pieces(&fields[i]);
            i += 1;
        }
        if self.tabled() {
            pieces |= 1;
        }
        16 * pieces
    }

    /// Bytes of a row's part of a stage in the file.
    pub(super) const fn part(self) -> u32 {
        let [columns, bytes] = self.unit();
        bytes * self.stage() / columns
    }

    /// Bytes of the grid in the encoding's lane table (`tenta_quant::packed_lanes`), and of what a block keeps of the
    /// table in shared memory: the grid and, where seven bits stand for eight signs, their masks.
    pub(super) const fn grid(self) -> [u32; 2] {
        match self {
            Self::Iq3S => [2048; 2],
            Self::Iq3Xxs => [1024, 2048],
            Self::Iq2S => [8192; 2],
            Self::Iq2Xs => [4096, 5120],
            Self::Iq2Xxs => [2048, 3072],
            Self::Iq1S => [16_384; 2],
            _ => [0; 2],
        }
    }

    /// Whether a program over these weights takes the encoding's lane table as its last argument.
    #[must_use]
    pub const fn tabled(self) -> bool {
        self.grid()[1] > 0
    }

    /// Whether 16 rows of a matrix lie together in tiles, so that their first row says where all of them are.
    pub(super) const fn tiled(self) -> bool {
        matches!(self, Self::Mxfp4Tiles)
    }

    /// Bytes of one row of `columns`, for whole pairs of spans alone, so that eight rows are whole 16-byte pieces. Tiles are
    /// whole pieces over any span.
    #[must_use]
    pub const fn stride(self, columns: u32) -> Option<u32> {
        let least = if self.tiled() { SPAN } else { 2 * SPAN };
        if columns == 0 || !columns.is_multiple_of(least) || columns > 1 << 16 {
            return None;
        }
        let [unit, bytes] = self.unit();
        Some(columns / unit * bytes)
    }

    /// The name of the encoding in a program's.
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Mxfp4 => "mxfp4",
            Self::Mxfp4Columns => "mxfp4_columns",
            Self::Mxfp4Tiles => "mxfp4_tiles",
            Self::Spans => "spans",
            Self::Threads => "threads",
            Self::Q6K => "q6_k",
            Self::Q5K => "q5_k",
            Self::Q4K => "q4_k",
            Self::Iq4Xs => "iq4_xs",
            Self::Iq3S => "iq3_s",
            Self::Iq3Xxs => "iq3_xxs",
            Self::Iq2S => "iq2_s",
            Self::Iq2Xs => "iq2_xs",
            Self::Iq2Xxs => "iq2_xxs",
            Self::Iq1S => "iq1_s",
        }
    }
}
