// =============================================================================
// File: lists.rs
// Description: List a wide pass's picks by expert on the card, as the tiles of its products and the places of their lines.
// Example: let kernel = NanoLists { parts: 1, tokens: 64 }.program(Target::Sm86, ListStep::Tiles)?;
// =============================================================================

//! Behind [`nano_route`](super::route::nano_route) under [`Jobs::Picks`](super::route::Jobs), whose heads name the ten experts of
//! every row. Three launches: [`ListStep::Marks`] sets a bit for each row that an expert has, [`ListStep::Order`] puts the experts
//! with the most rows first and tells each where its lines and tiles start, and [`ListStep::Tiles`] writes them. **The rows of an
//! expert stand in the order of their numbers**, so no list depends on which card picked for a row, nor on what ran first.
//!
//! No count comes back to the host. A product is launched for the most tiles that so many rows can have
//! ([`NanoLists::most`]), and those behind the last one have no tokens. That a launch can be made for the most there can be is
//! QEngine's idea, as is the card's own list.
//!
//! **Lists.** One for each part of the up products, then the down product's, `stride` bytes apart, each a tile of
//! [`int8_tile`] behind another. The tiles name their rows from the start of their own list on.

use super::int8::int8_tile;
use super::residual::{NANO_LOCAL_ROW, NANO_PACKET_HEAD};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
use tenta_execution_artifact::NEMOCHONK_EXPERTS;

const EXPERTS: u32 = NEMOCHONK_EXPERTS as u32;
const PICKS: u32 = tenta_schedule::nemochonk::PICKS as u32;
const HEAD: u32 = NANO_PACKET_HEAD as u32;
/// Most rows of a pass, a bit each.
pub const LISTED_ROWS: usize = 8192;
/// Rows of a block of the first launch, whose bits are 16 bytes an expert.
const CHUNK: u32 = 128;
const CHUNKS: u32 = LISTED_ROWS as u32 / CHUNK;
/// Bytes of an expert's bits, and of those of all.
const MARKS: u32 = 16 * CHUNKS;
pub const LIST_MARKS: usize = (EXPERTS * MARKS) as usize;
/// Bytes of where the experts' lines and tiles start and of how many they have.
pub const LIST_STARTS: usize = 8 * EXPERTS as usize;
/// The lines of a word that counts both, and the tiles above them.
const LINES: u32 = 20;
const _: () = assert!(PICKS * (LISTED_ROWS as u32) < 1 << LINES);
/// Lanes of a block of the last launch, a word of an expert's bits each.
const WORDS: u32 = LISTED_ROWS as u32 / 32;

/// One of the three launches, in their order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListStep {
    /// Bind the heads, the bits and `rows`.
    Marks,
    /// Bind the bits, the starts, the lists, their `stride`, the `chunks` of the pass and the `most` tiles of a list.
    Order,
    /// Bind the heads, the bits, the starts, the lists, their `stride`, the `chunks`, the bytes of a part of an expert `up`, of an
    /// expert `down`, how far behind the lists the pass's coded rows and the activated lines start, and the bytes of one of each.
    Tiles,
}

impl ListStep {
    pub const ALL: [Self; 3] = [Self::Marks, Self::Order, Self::Tiles];
}

/// The lists of a card whose experts have so many parts, for products of so many tokens a tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NanoLists {
    pub parts: u32,
    pub tokens: u32,
}

impl NanoLists {
    /// Bytes of a tile.
    const fn tile(self) -> u32 {
        int8_tile(self.tokens as usize) as u32
    }

    /// The most tiles of a list over `rows`: every expert that has rows may end inside a tile.
    #[must_use]
    pub const fn most(self, rows: usize) -> usize {
        let picks = rows * PICKS as usize;
        let ends = if picks < EXPERTS as usize {
            picks
        } else {
            EXPERTS as usize
        };
        (picks + ends * (self.tokens as usize - 1)) / self.tokens as usize
    }

    /// Bytes of a list over `rows`.
    #[must_use]
    pub const fn bytes(self, rows: usize) -> usize {
        (self.most(rows) * self.tile() as usize).next_multiple_of(16)
    }

    /// The chunks of `rows`.
    #[must_use]
    pub const fn chunks(rows: usize) -> usize {
        rows.div_ceil(CHUNK as usize)
    }

    /// The launch of a step over a pass of `rows`.
    #[must_use]
    pub fn grid(step: ListStep, rows: usize) -> Option<LaunchConfig> {
        let (grid, block) = match step {
            ListStep::Marks => (Self::chunks(rows) as u32, EXPERTS),
            ListStep::Order => (1, EXPERTS),
            ListStep::Tiles => (EXPERTS, WORDS),
        };
        (1..=LISTED_ROWS).contains(&rows).then_some(LaunchConfig {
            grid: [grid, 1, 1],
            block: [block, 1, 1],
            dynamic_shared_bytes: 0,
        })
    }

    /// # Errors
    /// No parts, a tile that is no power of two of tokens or so narrow that the most rows have more tiles than a list counts,
    /// invalid PTX or an unsupported target.
    pub fn program(self, target: Target, step: ListStep) -> Result<PtxKernel, EmitError> {
        if !(1..=8).contains(&self.parts)
            || !self.tokens.is_power_of_two()
            || !(8..=128).contains(&self.tokens)
            || self.most(LISTED_ROWS) >= 1 << (32 - LINES)
        {
            return Err(EmitError::BadOperand("Nano lists of experts"));
        }
        match step {
            ListStep::Marks => marks(target),
            ListStep::Order => self.order(target),
            ListStep::Tiles => self.tiles(target),
        }
    }

    fn order(self, target: Target) -> Result<PtxKernel, EmitError> {
        let name = format!("nano_list_order_{}_{}", self.parts, self.tokens);
        let mut k = KernelBuilder::new(target, &name)?;
        k.exact_block([EXPERTS, 1, 1])?;
        k.shared(4 * EXPERTS, 0);
        for name in ["marks", "starts", "lists"] {
            k.param(name, ArgKind::Ptr)?;
        }
        for name in ["stride", "chunks", "most"] {
            k.param(name, ArgKind::U32)?;
        }
        let [marks, starts, lists] = pointers(&mut k, ["marks", "starts", "lists"])?;
        let [stride, chunks, most] = pointers(&mut k, ["stride", "chunks", "most"])?;
        let [lane, base, own, count, left] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let [p, above, equal, front] = std::array::from_fn(|_| k.reg(RegClass::Pred));
        k.line(format!("mov.u32 {lane}, %tid.x;"));
        k.line(format!("mov.u32 {base}, smem;"));
        k.line(format!("mad.wide.u32 {marks}, {lane}, {MARKS}, {marks};"));

        // a lane an expert counts its rows
        let words: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
        k.line(format!("mov.u32 {count}, 0;"));
        k.line(format!("mov.b32 {left}, {chunks};"));
        k.label("counting")?;
        load_quad(&mut k, "global", words, marks, 0);
        for word in words {
            k.line(format!("popc.b32 {word}, {word};"));
            k.line(format!("add.u32 {count}, {count}, {word};"));
        }
        k.line(format!("add.u64 {marks}, {marks}, 16;"));
        k.line(format!("sub.u32 {left}, {left}, 1;"));
        k.line(format!("setp.ne.u32 {p}, {left}, 0;"));
        k.line(format!("@{p} bra counting;"));
        let key = k.reg(RegClass::B32);
        k.line(format!("add.u32 {key}, {count}, {};", self.tokens - 1));
        k.line(format!("shr.u32 {key}, {key}, {};", self.tokens.ilog2()));
        k.line(format!("shl.b32 {key}, {key}, {LINES};"));
        k.line(format!("or.b32 {key}, {key}, {count};"));
        k.line(format!("mad.lo.u32 {own}, {lane}, 4, {base};"));
        k.line(format!("st.shared.u32 [{own}], {key};"));
        k.line("bar.sync 0;");

        // more rows have no fewer tiles, so the word with both orders the experts as their rows do, and equals by their numbers
        const TURN: u32 = 8;
        let [before, whole, place, at] = std::array::from_fn(|_| k.reg(RegClass::B32));
        for sum in [before, whole, place] {
            k.line(format!("mov.u32 {sum}, 0;"));
        }
        k.line(format!("mov.b32 {at}, {base};"));
        k.label("ranking")?;
        for quad in 0..TURN {
            load_quad(&mut k, "shared", words, at, 16 * quad);
            for word in words {
                k.line(format!("setp.gt.u32 {above}, {word}, {key};"));
                k.line(format!("setp.eq.u32 {equal}, {word}, {key};"));
                k.line(format!("setp.gt.u32 {front}, {lane}, {place};"));
                k.line(format!("and.pred {equal}, {equal}, {front};"));
                k.line(format!("or.pred {above}, {above}, {equal};"));
                k.line(format!("@{above} add.u32 {before}, {before}, {word};"));
                k.line(format!("add.u32 {whole}, {whole}, {word};"));
                k.line(format!("add.u32 {place}, {place}, 1;"));
            }
        }
        k.line(format!("add.u32 {at}, {at}, {};", 16 * TURN));
        k.line(format!("setp.lt.u32 {p}, {place}, {EXPERTS};"));
        k.line(format!("@{p} bra ranking;"));
        k.line(format!("mad.wide.u32 {starts}, {lane}, 8, {starts};"));
        k.line(format!("st.global.v2.u32 [{starts}], {{{before}, {key}}};"));

        // the tiles behind the last one have no tokens
        let [end, none] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let to = k.reg(RegClass::B64);
        k.line(format!("shr.u32 {end}, {whole}, {LINES};"));
        k.line(format!("mov.u32 {none}, 0;"));
        k.line(format!("mov.b32 {place}, {lane};"));
        k.label("emptying")?;
        k.line(format!("setp.ge.u32 {p}, {place}, {most};"));
        k.line(format!("@{p} bra done;"));
        k.line(format!("setp.lt.u32 {p}, {place}, {end};"));
        k.line(format!("@{p} bra full;"));
        k.line(format!(
            "mad.wide.u32 {to}, {place}, {}, {lists};",
            self.tile()
        ));
        for list in 0..=self.parts {
            if list > 0 {
                k.line(format!("mad.wide.u32 {to}, {stride}, 1, {to};"));
            }
            k.line(format!("st.global.u32 [{to}+4], {none};"));
        }
        k.label("full")?;
        k.line(format!("add.u32 {place}, {place}, {EXPERTS};"));
        k.line("bra emptying;");
        k.label("done")?;
        k.line("ret;");
        k.finish()
    }

    fn tiles(self, target: Target) -> Result<PtxKernel, EmitError> {
        const WARPS: u32 = WORDS / 32;
        let name = format!("nano_list_tiles_{}_{}", self.parts, self.tokens);
        let mut k = KernelBuilder::new(target, &name)?;
        k.exact_block([WORDS, 1, 1])?;
        k.shared(4 * WARPS, 0);
        let views = ["heads", "marks", "starts", "lists"];
        let words = [
            "stride", "chunks", "up", "down", "codes", "lines", "coded", "line",
        ];
        for name in views {
            k.param(name, ArgKind::Ptr)?;
        }
        for name in words {
            k.param(name, ArgKind::U32)?;
        }
        let [heads, marks, starts, lists] = pointers(&mut k, views)?;
        let [
            stride,
            chunks,
            up,
            down,
            codes,
            lines,
            coded_bytes,
            line_bytes,
        ] = pointers(&mut k, words)?;
        let [lane, warp, expert, first, count, tile] =
            std::array::from_fn(|_| k.reg(RegClass::B32));
        let [p, valid] = std::array::from_fn(|_| k.reg(RegClass::Pred));
        k.line(format!("mov.u32 {lane}, %tid.x;"));
        k.line(format!("shr.u32 {warp}, {lane}, 5;"));
        k.line(format!("mov.u32 {expert}, %ctaid.x;"));
        k.line(format!("mad.wide.u32 {starts}, {expert}, 8, {starts};"));
        k.line(format!(
            "ld.global.v2.u32 {{{first}, {count}}}, [{starts}];"
        ));
        k.line(format!("and.b32 {count}, {count}, {};", (1 << LINES) - 1));
        k.line(format!("setp.eq.u32 {p}, {count}, 0;"));
        k.line(format!("@{p} ret;"));
        k.line(format!("shr.u32 {tile}, {first}, {LINES};"));
        k.line(format!("and.b32 {first}, {first}, {};", (1 << LINES) - 1));

        // a lane's word of the expert's bits, and the expert's rows in front of it
        let [bits, index, sum, near, base, at] = std::array::from_fn(|_| k.reg(RegClass::B32));
        k.line(format!("mov.u32 {bits}, 0;"));
        k.line(format!("shr.u32 {at}, {lane}, 2;"));
        k.line(format!("setp.lt.u32 {p}, {at}, {chunks};"));
        k.line(format!("mad.wide.u32 {marks}, {expert}, {MARKS}, {marks};"));
        k.line(format!("mad.wide.u32 {marks}, {lane}, 4, {marks};"));
        k.line(format!("@{p} ld.global.u32 {bits}, [{marks}];"));
        k.line(format!("popc.b32 {index}, {bits};"));
        k.line(format!("mov.b32 {sum}, {index};"));
        for distance in [1, 2, 4, 8, 16] {
            k.line(format!(
                "shfl.sync.up.b32 {near}|{valid}, {sum}, {distance}, 0, 0xffffffff;"
            ));
            k.line(format!("@{valid} add.u32 {sum}, {sum}, {near};"));
        }
        k.line(format!("mov.u32 {base}, smem;"));
        k.line(format!("mad.lo.u32 {at}, {warp}, 4, {base};"));
        k.line(format!("and.b32 {near}, {lane}, 31;"));
        k.line(format!("setp.eq.u32 {p}, {near}, 31;"));
        k.line(format!("@{p} st.shared.u32 [{at}], {sum};"));
        k.line("bar.sync 0;");
        k.line(format!("sub.u32 {index}, {sum}, {index};"));
        for other in 0..WARPS - 1 {
            k.line(format!("ld.shared.u32 {near}, [{base}+{}];", 4 * other));
            k.line(format!("setp.lt.u32 {p}, {other}, {warp};"));
            k.line(format!("@{p} add.u32 {index}, {index}, {near};"));
        }

        k.label("row")?;
        k.line(format!("setp.eq.u32 {p}, {bits}, 0;"));
        k.line(format!("@{p} bra done;"));
        let [row, next, line] = std::array::from_fn(|_| k.reg(RegClass::B32));
        k.line(format!("brev.b32 {row}, {bits};"));
        k.line(format!("clz.b32 {row}, {row};"));
        k.line(format!("mad.lo.u32 {row}, {lane}, 32, {row};"));
        k.line(format!("sub.u32 {next}, {bits}, 1;"));
        k.line(format!("and.b32 {bits}, {bits}, {next};"));
        k.line(format!("add.u32 {line}, {first}, {index};"));

        // the line of the row's pick goes where the pick named this expert, which no other block looks for
        let head = k.reg(RegClass::B64);
        let own = k.reg(RegClass::B32);
        let ids: [Reg; 10] = std::array::from_fn(|_| k.reg(RegClass::B32));
        k.line(format!("mad.wide.u32 {head}, {row}, {HEAD}, {heads};"));
        k.line(format!(
            "ld.global.v2.u32 {{{}, {}}}, [{head}+40];",
            ids[0], ids[1]
        ));
        for quad in 0..2 {
            let ids = std::array::from_fn(|i| ids[2 + 4 * quad + i]);
            load_quad(&mut k, "global", ids, head, 48 + 16 * quad as u32);
        }
        k.line(format!("mov.u32 {own}, 0;"));
        for (pick, id) in ids.iter().enumerate().skip(1) {
            k.line(format!("setp.eq.u32 {p}, {id}, {expert};"));
            k.line(format!("@{p} mov.u32 {own}, {};", 4 * pick));
        }
        k.line(format!("mad.wide.u32 {head}, {own}, 1, {head};"));
        k.line(format!("add.u32 {own}, {line}, {NANO_LOCAL_ROW};"));
        k.line(format!("st.global.u32 [{head}+40], {own};"));

        // where the row stands in a tile, and what the tiles of every list read there
        let [slot, token, tokens, known, matrix, size] =
            std::array::from_fn(|_| k.reg(RegClass::B32));
        let to = k.reg(RegClass::B64);
        let [starting, ending] = std::array::from_fn(|_| k.reg(RegClass::Pred));
        k.line(format!("shr.u32 {slot}, {index}, {};", self.tokens.ilog2()));
        k.line(format!("add.u32 {slot}, {slot}, {tile};"));
        k.line(format!("and.b32 {token}, {index}, {};", self.tokens - 1));
        k.line(format!("sub.u32 {tokens}, {count}, {index};"));
        k.line(format!("setp.eq.u32 {ending}, {tokens}, 1;"));
        k.line(format!("min.u32 {tokens}, {tokens}, {};", self.tokens));
        k.line(format!("setp.eq.u32 {starting}, {token}, 0;"));
        k.line(format!("min.u32 {known}, {index}, 1;"));
        k.line(format!(
            "mad.wide.u32 {to}, {slot}, {}, {lists};",
            self.tile()
        ));
        let inputs: Vec<Reg> = (0..=self.parts).map(|_| k.reg(RegClass::B32)).collect();
        for (list, input) in inputs.iter().enumerate() {
            let list = list as u32;
            if list < self.parts {
                k.line(format!(
                    "mad.lo.u32 {input}, {row}, {coded_bytes}, {codes};"
                ));
                k.line(format!("mov.b32 {size}, {up};"));
                k.line(format!(
                    "mad.lo.u32 {matrix}, {expert}, {}, {list};",
                    self.parts
                ));
            } else {
                k.line(format!(
                    "mad.lo.u32 {input}, {line}, {line_bytes}, {lines};"
                ));
                k.line(format!("mov.b32 {size}, {down};"));
                k.line(format!("mov.b32 {matrix}, {expert};"));
            }
            k.line(format!("mul.lo.u32 {matrix}, {matrix}, {size};"));
            k.line(format!("mul.lo.u32 {size}, {stride}, {list};"));
            k.line(format!("sub.u32 {input}, {input}, {size};"));
            if list > 0 {
                k.line(format!("mad.wide.u32 {to}, {stride}, 1, {to};"));
            }
            k.line(format!(
                "@{starting} st.global.v4.u32 [{to}], {{{matrix}, {tokens}, {line}, {known}}};"
            ));
        }

        // the last row of an expert fills its tile
        k.label("token")?;
        k.line(format!(
            "mad.wide.u32 {to}, {slot}, {}, {lists};",
            self.tile()
        ));
        k.line(format!("mad.wide.u32 {to}, {token}, 4, {to};"));
        for (list, input) in inputs.iter().enumerate() {
            if list > 0 {
                k.line(format!("mad.wide.u32 {to}, {stride}, 1, {to};"));
            }
            k.line(format!("st.global.u32 [{to}+16], {input};"));
        }
        k.line(format!("add.u32 {token}, {token}, 1;"));
        k.line(format!(
            "setp.lt.and.u32 {p}, {token}, {}, {ending};",
            self.tokens
        ));
        k.line(format!("@{p} bra token;"));
        k.line(format!("add.u32 {index}, {index}, 1;"));
        k.line("bra row;");
        k.label("done")?;
        k.line("ret;");
        k.finish()
    }
}

fn pointers<const N: usize>(
    k: &mut KernelBuilder,
    names: [&str; N],
) -> Result<[Reg; N], EmitError> {
    let mut found = Vec::with_capacity(N);
    for name in names {
        found.push(k.ld_param(name)?);
    }
    found
        .try_into()
        .map_err(|_| EmitError::BadOperand("Nano list parameters"))
}

fn load_quad(k: &mut KernelBuilder, space: &str, [a, b, c, d]: [Reg; 4], from: Reg, at: u32) {
    k.line(format!(
        "ld.{space}.v4.u32 {{{a}, {b}, {c}, {d}}}, [{from}+{at}];"
    ));
}

/// Every pick of the block's rows sets its row's bit of its expert.
fn marks(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_list_marks")?;
    k.exact_block([EXPERTS, 1, 1])?;
    k.shared(16 * EXPERTS, 0);
    for name in ["heads", "marks"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("rows", ArgKind::U32)?;
    let [heads, marks, rows] = pointers(&mut k, ["heads", "marks", "rows"])?;
    let [lane, chunk, base, own, none, pick] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {chunk}, %ctaid.x;"));
    k.line(format!("mov.u32 {base}, smem;"));
    k.line(format!("mad.lo.u32 {own}, {lane}, 16, {base};"));
    k.line(format!("mov.u32 {none}, 0;"));
    k.line(format!(
        "st.shared.v4.u32 [{own}], {{{none}, {none}, {none}, {none}}};"
    ));
    k.line("bar.sync 0;");
    let [row, gate, bit, expert] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let head = k.reg(RegClass::B64);
    k.line(format!("mov.b32 {pick}, {lane};"));
    k.label("pick")?;
    k.line(format!("setp.ge.u32 {p}, {pick}, {};", CHUNK * PICKS));
    k.line(format!("@{p} bra marked;"));
    k.line(format!("div.u32 {row}, {pick}, {PICKS};"));
    k.line(format!("mul.lo.u32 {gate}, {row}, {PICKS};"));
    k.line(format!("sub.u32 {gate}, {pick}, {gate};"));
    k.line(format!("mov.u32 {bit}, 1;"));
    k.line(format!("and.b32 {expert}, {row}, 31;"));
    k.line(format!("shl.b32 {bit}, {bit}, {expert};"));
    k.line(format!("add.u32 {pick}, {pick}, {EXPERTS};"));
    let whole = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {whole}, {chunk}, {CHUNK}, {row};"));
    k.line(format!("setp.ge.u32 {p}, {whole}, {rows};"));
    k.line(format!("@{p} bra marked;"));
    k.line(format!("mad.wide.u32 {head}, {whole}, {HEAD}, {heads};"));
    k.line(format!("mad.wide.u32 {head}, {gate}, 4, {head};"));
    k.line(format!("ld.global.u32 {expert}, [{head}+40];"));
    k.line(format!("and.b32 {expert}, {expert}, {};", EXPERTS - 1));
    k.line(format!("mad.lo.u32 {expert}, {expert}, 16, {base};"));
    k.line(format!("shr.u32 {row}, {row}, 5;"));
    k.line(format!("mad.lo.u32 {expert}, {row}, 4, {expert};"));
    k.line(format!("atom.shared.or.b32 {row}, [{expert}], {bit};"));
    k.line("bra pick;");
    k.label("marked")?;
    k.line("bar.sync 0;");
    let words: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
    load_quad(&mut k, "shared", words, own, 0);
    k.line(format!("mad.wide.u32 {marks}, {lane}, {MARKS}, {marks};"));
    k.line(format!("mad.wide.u32 {marks}, {chunk}, 16, {marks};"));
    let [a, b, c, d] = words;
    k.line(format!(
        "st.global.v4.u32 [{marks}], {{{a}, {b}, {c}, {d}}};"
    ));
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
#[path = "lists/tests.rs"]
mod tests;
