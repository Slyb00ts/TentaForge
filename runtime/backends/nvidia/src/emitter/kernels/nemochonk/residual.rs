// =============================================================================
// File: residual.rs
// Description: The host arithmetic between two Nano operators of each row, as two card programs.
// Example: let launch = nano_latent_grid([30800, 30720, 3072, 3072])?;
// =============================================================================

//! Both programs repeat functions of `tenta_schedule::nemochonk` on the coordinator, so the residual streams
//! of a decode row or a prompt block stay there. Every product and every sum rounds on its own, in the host's
//! order, and one lane adds the energy serially. Finite rows have the host's bits. The bits of a NaN are not
//! part of this.
//!
//! A launch has one workgroup a token, and no workgroup reads or writes another token's rows. A row therefore
//! has the same bits alone and inside any block.

use super::block::MOST_TOKENS;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Width of one hidden row and of one routed latent row.
const HIDDEN: u32 = 3072;
pub(crate) const EXPERT_WIDTH: usize = 768;
const LATENT: u32 = EXPERT_WIDTH as u32;
/// Bytes of one read record of [`nano_residual`]: three stream coefficients,
/// one word of padding and the norm gain. A write record holds nine mix
/// coefficients and then three update gains.
pub const NANO_READ_BYTES: usize = 16 + 4 * HIDDEN as usize;
pub const NANO_WRITE_BYTES: usize = 48;
/// Bytes of one token in the packet of [`nano_latent`]: ten gate weights, ten
/// row indices and room for ten peer rows. The weights and indices of every
/// token come before the first peer row.
pub const NANO_PACKET_HEAD: usize = 80;
pub const NANO_PACKET_BYTES: usize = NANO_PACKET_HEAD + 10 * 4 * LATENT as usize;
/// A row index from here on counts the coordinator's own expert rows.
pub const NANO_LOCAL_ROW: u32 = 1 << 16;
const _: () = assert!(10 * MOST_TOKENS <= NANO_LOCAL_ROW as usize);

/// One workgroup of `lanes` for each token.
fn launch(tokens: usize, lanes: u32) -> Option<LaunchConfig> {
    (1..=MOST_TOKENS).contains(&tokens).then_some(LaunchConfig {
        grid: [tokens as u32, 1, 1],
        block: [lanes, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Exact byte views for one residual turn, in binding order: the streams, the
/// update, the second update, the write record, the read records, the first
/// row and the second row. The update's bytes give the token count, and every
/// view but the records has that many rows.
pub fn nano_residual_grid(bytes: [usize; 7], terms: u32, reads: u32) -> Option<LaunchConfig> {
    let tokens = bytes[1] / (4 * HIDDEN as usize);
    let shape = launch(tokens, 512)?;
    let rows = tokens * 4 * HIDDEN as usize;
    let needs = [
        3 * rows,
        rows,
        rows,
        NANO_WRITE_BYTES,
        reads as usize * NANO_READ_BYTES,
        rows,
        rows,
    ];
    (terms <= 2 && (1..=2).contains(&reads) && bytes == needs).then_some(shape)
}

/// Apply one operator update to the three residual streams of every token and
/// read the rows that the next operators start from. Bind the streams as
/// [tokens,3,3072] and the updates and rows as [tokens,3072]. The records are
/// the same for every token. No terms start a token: every stream becomes the
/// update. One term writes the update and two terms write the sum
/// of both updates, as `write_streams` of tenta-schedule does. Each of the one
/// or two reads then combines the new streams, normalizes and applies its
/// gain, as `read_streams` does. Every product, every sum and the serial
/// energy sum follow the host in FP32, so finite rows are the host's bits.
/// A read that the host would refuse leaves a NaN in the streams. It stays
/// there through every later turn, so a later host check cannot miss it.
/// A token's updates are consumed before its first row is written, so they may
/// lie on its own rows. In a launch of several tokens they must not reach
/// another token's rows. All other views are disjoint. The second update is
/// read for two terms only and the second row is written for two reads only.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_residual(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_residual")?;
    k.exact_block([512, 1, 1])?;
    k.shared(2 * 4 * HIDDEN, 0);
    for name in ["streams", "update", "extra", "write", "read", "row", "kept"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["terms", "reads"] {
        k.param(name, ArgKind::U32)?;
    }
    let streams = k.ld_param("streams")?;
    let update = k.ld_param("update")?;
    let extra = k.ld_param("extra")?;
    let write = k.ld_param("write")?;
    let read = k.ld_param("read")?;
    let row = k.ld_param("row")?;
    let kept = k.ld_param("kept")?;
    let terms = k.ld_param("terms")?;
    let reads = k.ld_param("reads")?;
    let [lane, token] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [shared, own, gains] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let [test, single, good] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    let [value, part, scale] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let mix: [Reg; 9] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let gain: [Reg; 3] = std::array::from_fn(|_| k.reg(RegClass::F32));
    // Six columns a lane, 512 apart. No lane reads another lane's column.
    let delta: [Reg; 6] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let cells: [[Reg; 3]; 6] =
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)));
    let next: [[Reg; 3]; 6] =
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)));
    let rows: [[Reg; 6]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u64 {shared}, smem;"));
    k.line(format!("mad.wide.u32 {own}, {lane}, 4, {shared};"));
    k.line(format!("mad.wide.u32 {gains}, {lane}, 4, {read};"));
    k.line(format!("mov.u32 {token}, %ctaid.x;"));
    for (p, rows) in [(streams, 3), (update, 1), (extra, 1), (row, 1), (kept, 1)] {
        let pitch = 4 * HIDDEN * rows;
        k.line(format!("mad.wide.u32 {p}, {token}, {pitch}, {p};"));
        k.line(format!("mad.wide.u32 {p}, {lane}, 4, {p};"));
    }
    k.line(format!("setp.lt.u32 {single}, {reads}, 2;"));
    for (i, d) in delta.iter().enumerate() {
        k.line(format!("ld.global.f32 {d}, [{update}+{}];", 2048 * i));
        for v in next[i] {
            k.line(format!("mov.f32 {v}, {d};"));
        }
    }
    k.line(format!("setp.eq.u32 {test}, {terms}, 0;"));
    k.line(format!("@{test} bra store_streams;"));
    k.line(format!("setp.lt.u32 {test}, {terms}, 2;"));
    k.line(format!("@{test} bra mix_streams;"));
    for (i, d) in delta.iter().enumerate() {
        k.line(format!("ld.global.f32 {value}, [{extra}+{}];", 2048 * i));
        k.line(format!("add.rn.f32 {d}, {d}, {value};"));
    }
    k.label("mix_streams")?;
    for (i, c) in mix.iter().chain(&gain).enumerate() {
        k.line(format!("ld.global.f32 {c}, [{write}+{}];", 4 * i));
    }
    for i in 0..6 {
        for (s, c) in cells[i].iter().enumerate() {
            k.line(format!(
                "ld.global.f32 {c}, [{streams}+{}];",
                12288 * s + 2048 * i
            ));
        }
        for (s, out) in next[i].iter().enumerate() {
            k.line(format!(
                "mul.rn.f32 {out}, {}, {};",
                mix[3 * s],
                cells[i][0]
            ));
            for (a, b) in [
                (mix[3 * s + 1], cells[i][1]),
                (mix[3 * s + 2], cells[i][2]),
                (gain[s], delta[i]),
            ] {
                k.line(format!("mul.rn.f32 {part}, {a}, {b};"));
                k.line(format!("add.rn.f32 {out}, {out}, {part};"));
            }
        }
    }
    k.label("store_streams")?;
    for (i, column) in next.iter().enumerate() {
        for (s, v) in column.iter().enumerate() {
            k.line(format!(
                "st.global.f32 [{streams}+{}], {v};",
                12288 * s + 2048 * i
            ));
        }
    }
    for (r, columns) in rows.iter().enumerate() {
        if r == 1 {
            k.line(format!("@{single} bra sum_rows;"));
        }
        for (s, c) in gain.iter().enumerate() {
            k.line(format!(
                "ld.global.f32 {c}, [{read}+{}];",
                NANO_READ_BYTES * r + 4 * s
            ));
        }
        for (i, out) in columns.iter().enumerate() {
            let [a, b, c] = next[i];
            k.line(format!("mul.rn.f32 {out}, {}, {a};", gain[0]));
            for (weight, v) in [(gain[1], b), (gain[2], c)] {
                k.line(format!("mul.rn.f32 {part}, {weight}, {v};"));
                k.line(format!("add.rn.f32 {out}, {out}, {part};"));
            }
            k.line(format!("mul.rn.f32 {part}, {out}, {out};"));
            k.line(format!(
                "st.shared.f32 [{own}+{}], {part};",
                12288 * r + 2048 * i
            ));
        }
    }
    k.label("sum_rows")?;
    k.line("bar.sync 0;");
    emit_serial_scale(&mut k, shared, lane, &reads.to_string(), HIDDEN)?;
    k.line("bar.sync 0;");
    k.line(format!("setp.eq.u32 {good}, {lane}, {lane};"));
    for (r, (columns, out)) in rows.iter().zip([row, kept]).enumerate() {
        if r == 1 {
            k.line(format!("@{single} bra check_rows;"));
        }
        k.line(format!("ld.shared.f32 {scale}, [{shared}+{}];", 12288 * r));
        for (i, v) in columns.iter().enumerate() {
            k.line(format!(
                "ld.global.f32 {value}, [{gains}+{}];",
                NANO_READ_BYTES * r + 16 + 2048 * i
            ));
            k.line(format!("mul.rn.f32 {v}, {v}, {scale};"));
            k.line(format!("mul.rn.f32 {v}, {v}, {value};"));
            k.line(format!("testp.finite.f32 {test}, {v};"));
            k.line(format!("and.pred {good}, {good}, {test};"));
            k.line(format!("st.global.f32 [{out}+{}], {v};", 2048 * i));
        }
    }
    k.label("check_rows")?;
    k.line(format!("mov.f32 {value}, 0f7fc00000;"));
    k.line(format!("@!{good} st.global.f32 [{streams}], {value};"));
    k.line("ret;");
    k.finish()
}

/// Lanes below `rows` each add the `width` squares of one shared row in index
/// order and replace its first word by 1 / sqrt(sum / width + 1e-5), all in
/// FP32 as the host norm does. A nonfinite sum becomes a NaN scale, where the
/// host refuses the row. The squares must be complete behind a barrier and
/// the scales need another one.
fn emit_serial_scale(
    k: &mut KernelBuilder,
    shared: Reg,
    lane: Reg,
    rows: &str,
    width: u32,
) -> Result<(), EmitError> {
    let [idle, again, finite] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    let [first, at] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let left = k.reg(RegClass::B32);
    let [total, scale] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let words: [[Reg; 4]; 16] =
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)));
    k.line(format!("setp.ge.u32 {idle}, {lane}, {rows};"));
    k.line(format!("@{idle} bra scale_ready;"));
    k.line(format!(
        "mad.wide.u32 {first}, {lane}, {}, {shared};",
        4 * width
    ));
    k.line(format!("mov.u64 {at}, {first};"));
    k.line(format!("mov.f32 {total}, 0f00000000;"));
    k.line(format!("mov.u32 {left}, {};", width / 64));
    k.label("sum_squares")?;
    for (i, [a, b, c, d]) in words.iter().enumerate() {
        k.line(format!(
            "ld.shared.v4.f32 {{{a}, {b}, {c}, {d}}}, [{at}+{}];",
            16 * i
        ));
    }
    for v in words.iter().flatten() {
        k.line(format!("add.rn.f32 {total}, {total}, {v};"));
    }
    k.line(format!("add.u64 {at}, {at}, 256;"));
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {left}, 0;"));
    k.line(format!("@{again} bra sum_squares;"));
    k.line(format!("testp.finite.f32 {finite}, {total};"));
    k.line(format!(
        "div.rn.f32 {scale}, {total}, 0f{:08X};",
        (width as f32).to_bits()
    ));
    k.line(format!(
        "add.rn.f32 {scale}, {scale}, 0f{:08X};",
        1e-5_f32.to_bits()
    ));
    k.line(format!("sqrt.rn.f32 {scale}, {scale};"));
    k.line(format!("div.rn.f32 {scale}, 0f3F800000, {scale};"));
    k.line(format!("@!{finite} mov.f32 {scale}, 0f7fc00000;"));
    k.line(format!("st.shared.f32 [{first}], {scale};"));
    k.label("scale_ready")?;
    Ok(())
}

/// Exact byte views for one routed reduction, in binding order: the packet,
/// the coordinator's expert rows, the norm gain and the latent rows, whose
/// bytes give the token count.
pub fn nano_latent_grid(bytes: [usize; 4]) -> Option<LaunchConfig> {
    let row = 4 * LATENT as usize;
    let tokens = bytes[3] / row;
    let shape = launch(tokens, 256)?;
    let needs = [
        tokens * NANO_PACKET_BYTES,
        tokens * 10 * row,
        row,
        tokens * row,
    ];
    (bytes == needs).then_some(shape)
}

/// Weight each token's ten expert rows in gate order, normalize the sum and
/// apply the gain, with the FP32 operations of `routed_output` in
/// tenta-schedule and in their order. The packet starts with ten gate weights
/// and ten row indices a token. An index below [`NANO_LOCAL_ROW`] counts the
/// packet's rows, and one from there on the coordinator's, over all tokens in
/// either case. A nonfinite row leaves every output of its token nonfinite.
/// The output overlaps no other view.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_latent(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_latent")?;
    k.exact_block([256, 1, 1])?;
    k.shared(4 * LATENT, 0);
    for name in ["packet", "local", "gain", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let packet = k.ld_param("packet")?;
    let local = k.ld_param("local")?;
    let gain = k.ld_param("gain")?;
    let out = k.ld_param("out")?;
    let [lane, slot, token] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [shared, own, peers, at] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let here = k.reg(RegClass::Pred);
    let [weight, value, scale] = std::array::from_fn(|_| k.reg(RegClass::F32));
    // Three columns a lane, 256 apart.
    let sums: [Reg; 3] = std::array::from_fn(|_| k.reg(RegClass::F32));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u64 {shared}, smem;"));
    k.line(format!("mad.wide.u32 {own}, {lane}, 4, {shared};"));
    // The peers' rows start behind the head of the last token.
    k.line(format!("mov.u32 {token}, %nctaid.x;"));
    k.line(format!(
        "mad.wide.u32 {peers}, {token}, {NANO_PACKET_HEAD}, {packet};"
    ));
    k.line(format!("mov.u32 {token}, %ctaid.x;"));
    for (p, pitch) in [(packet, NANO_PACKET_HEAD as u32), (out, 4 * LATENT)] {
        k.line(format!("mad.wide.u32 {p}, {token}, {pitch}, {p};"));
    }
    for p in [peers, local, gain, out] {
        k.line(format!("mad.wide.u32 {p}, {lane}, 4, {p};"));
    }
    for v in sums {
        k.line(format!("mov.f32 {v}, 0f00000000;"));
    }
    for i in 0..10 {
        k.line(format!("ld.global.f32 {weight}, [{packet}+{}];", 4 * i));
        k.line(format!("ld.global.u32 {slot}, [{packet}+{}];", 40 + 4 * i));
        k.line(format!("setp.ge.u32 {here}, {slot}, {NANO_LOCAL_ROW};"));
        k.line(format!("selp.b64 {at}, {local}, {peers}, {here};"));
        k.line(format!("@{here} sub.u32 {slot}, {slot}, {NANO_LOCAL_ROW};"));
        k.line(format!("mad.wide.u32 {at}, {slot}, {}, {at};", 4 * LATENT));
        for (j, sum) in sums.iter().enumerate() {
            k.line(format!("ld.global.f32 {value}, [{at}+{}];", 1024 * j));
            k.line(format!("mul.rn.f32 {value}, {value}, {weight};"));
            k.line(format!("add.rn.f32 {sum}, {sum}, {value};"));
        }
    }
    for (j, sum) in sums.iter().enumerate() {
        k.line(format!("mul.rn.f32 {value}, {sum}, {sum};"));
        k.line(format!("st.shared.f32 [{own}+{}], {value};", 1024 * j));
    }
    k.line("bar.sync 0;");
    emit_serial_scale(&mut k, shared, lane, "1", LATENT)?;
    k.line("bar.sync 0;");
    k.line(format!("ld.shared.f32 {scale}, [{shared}];"));
    for (j, sum) in sums.iter().enumerate() {
        k.line(format!("ld.global.f32 {value}, [{gain}+{}];", 1024 * j));
        k.line(format!("mul.rn.f32 {sum}, {sum}, {scale};"));
        k.line(format!("mul.rn.f32 {sum}, {sum}, {value};"));
        k.line(format!("st.global.f32 [{out}+{}], {sum};", 1024 * j));
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests;
