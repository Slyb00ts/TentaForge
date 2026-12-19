// =============================================================================
// File: copy_flat.rs
// Description: The one kernel a state tier needs: the device copies a flat byte range from one buffer to another, so a key/value prefix leaves the card by being written rather than read. The depth of the load pipeline is a parameter and the sweep that chose it is in the doc.
// Example: kernel-forge copy-flat backends/amd/asm/copy_flat_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

/// Bytes one load and one store move: a `dwordx4`, the widest this ISA has.
pub const BYTES_PER_QUAD: usize = 16;

/// Threads of a workgroup, which is this backend's ordinary width.
pub const THREADS: usize = 256;

/// **Quads one thread moves, and the whole of this kernel's tuning.**
///
/// A copy is bound by memory latency long before it is bound by bandwidth: one load per thread,
/// waited on immediately, leaves the memory pipeline with a single request in flight and the wave
/// stalled for its whole round trip. Issuing `UNROLL` loads before waiting on the first is what
/// fills it, and it is the same shape `q4_gemv`'s three-slot pipeline already uses.
///
/// **Measured on `0000:07:00.0`, 80 MiB, best of five, round trip byte-exact each time.**
/// `evidence/TF-P02-020/raw/copy-unroll-sweep-2026-08-28.txt`:
///
/// | unroll | VGPR granule | capture (device→host) | restore (host→device) |
/// |---|---|---|---|
/// | 1 | 0 | 20 507 MB/s | 22 451 MB/s |
/// | **2** | **1** | 20 019 MB/s | **26 148 MB/s** |
/// | 4 | 3 | 20 011 MB/s | 26 206 MB/s |
/// | 8 | 6 | 19 960 MB/s | 26 381 MB/s |
///
/// **Two is the answer and the sweep is why.** Capture is flat within noise at every depth: it is
/// bound by the write direction of the link and not by load latency, so nothing a deeper pipeline
/// does reaches it. Restore gains `3.7 GB/s` going from one slot to two and then `0.2 GB/s` across
/// the whole of two to eight — while the register allocation goes from sixteen to fifty-six, which
/// is occupancy a real workload beside this copy would want. A depth chosen because it sounded deep
/// would have paid for nothing.
///
/// A workgroup moves `THREADS * UNROLL * BYTES_PER_QUAD` bytes.
pub const UNROLL: usize = 2;

/// `out[i] = in[i]` over a flat range of `dwordx4` quads.
///
/// **Why this kernel exists at all**, in one sentence a reader should not have to reconstruct: a
/// host read of device memory runs at `47.9 MB/s` on this board and a host *write* at
/// `22 945 MB/s` — measured, `evidence/TF-P02-020/what-it-costs-to-move-a-prefix.md` — so a prefix
/// can be put back by the host and cannot be taken out by it. Taking it out is this dispatch: the
/// card writes the bytes into a host-visible buffer, which is the same move that took the decode
/// logits readback from `2 466 µs` to `57 µs`.
///
/// The tail is handled by the bound rather than by a second kernel: every thread checks its own
/// quad against the count, so a range that is not a whole number of workgroups costs idle lanes and
/// never a store past the end.
pub fn write() -> String {
    write_with(UNROLL)
}

/// The same kernel at a chosen pipeline depth, which is what the sweep dispatches.
pub fn write_with(unroll: usize) -> String {
    let mut out = Source::new(
        "copy_flat_gfx1201_v1.s",
        "Project-owned gfx1201 flat copy: dwordx4 per slot with several loads in flight, so a key/value prefix leaves the device by being written by it rather than read across the aperture.",
    );
    out.comment("s[4:5] destination, s[6:7] source, s8 quads of sixteen bytes");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dword s8, s[0:1], 0x10");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the workgroup identifier this dispatch put in ttmp9");
    out.line("s_mov_b32 s9, ttmp9");
    body(&mut out, unroll);
    out.finish()
}

/// Bytes a prefetch reads one dword of: a memory request's sector, so every sector of the range lands in L2.
pub const PREFETCH_SECTOR: usize = 64;

/// Threads of a prefetch workgroup: a pair of waves, the persistent program's narrow body.
pub const PREFETCH_THREADS: usize = 64;

/// Sectors one prefetch thread reads, every load issued before the first is waited on.
pub const PREFETCH_UNROLL: usize = 4;

/// **A load-only prefetch of a byte range** (TF-P02-140 stage 2, the overlap beside a tensor group's flag wait): one
/// dword of every [`PREFETCH_SECTOR`] bytes of the range read and dropped, so the range stands in L2 and the MALL for
/// the product after the wait. `s[4:5]` the range's first byte, `s6` its sectors (at least one); workgroup `g` reads
/// sectors `g · 256 + slot · 64 + thread`, a sector past the range read as the range's last (a load, so the repeat
/// costs a lane and writes nothing). Nothing is stored and no lane is masked.
pub fn write_prefetch() -> String {
    let mut out = Source::new(
        "prefetch_lines_gfx1201_v1.s",
        "Project-owned gfx1201 load-only prefetch: one dword of every 64-byte sector of a byte range read and dropped, four loads in flight a thread, so the range stands in the card's caches for the product after a tensor group's flag wait.",
    );
    out.comment("s[4:5] the range's first byte, s6 its sectors of sixty-four bytes (at least one)");
    out.line("s_load_dwordx2 s[4:5], s[0:1], 0x0");
    out.line("s_load_dword s6, s[0:1], 0x8");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the workgroup identifier this dispatch put in ttmp9: its first sector, and the range's last");
    out.line("s_mov_b32 s9, ttmp9");
    out.line(&format!(
        "s_mul_i32 s10, s9, {}",
        PREFETCH_THREADS * PREFETCH_UNROLL
    ));
    out.line("s_sub_u32 s7, s6, 1");
    out.line("v_add_u32 v1, s10, v0");
    for slot in 0..PREFETCH_UNROLL {
        let address = 2 + slot;
        out.line(&format!(
            "v_add_u32 v{address}, {}, v1",
            slot * PREFETCH_THREADS
        ));
        out.line(&format!("v_min_u32 v{address}, s7, v{address}"));
        out.line(&format!(
            "v_lshlrev_b32 v{address}, {}, v{address}",
            PREFETCH_SECTOR.trailing_zeros()
        ));
    }
    for slot in 0..PREFETCH_UNROLL {
        out.line(&format!(
            "global_load_dword v{}, v{}, s[4:5]",
            2 + PREFETCH_UNROLL + slot,
            2 + slot
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// Ranges one list copy moves at most: seven, every peer of a group of eight, each a
/// destination, a source and a quad count of eight bytes after the list's two words.
pub const LIST_RANGES: usize = 7;

/// Where a list copy's first range starts in its arguments, past its range count and its
/// workgroups a range.
pub const LIST_FIRST: usize = 8;

/// Bytes one range of a list copy's arguments takes: destination, source, quads.
pub const LIST_RANGE_BYTES: usize = 24;

/// **Up to [`LIST_RANGES`] flat copies in one dispatch** (ADR-0049 slice S24-9): a tensor group's
/// two-shot all-reduce moves one slice to each of its `N − 1` peers, and a dispatch a slice would
/// overrun the argument arena a pass's plan is published into for a group of eight. The range
/// count at `0x0` and the workgroups each range takes at `0x4`; range `r` at `0x8 + 24 r`
/// (destination, source, quads). Workgroup `g` copies range `g / w`'s workgroup `g mod w` with
/// [`write`]'s own body, bounded quad by quad as there, so a range that is not whole workgroups
/// is copied whole and nothing past it is written.
pub fn write_list() -> String {
    let mut out = Source::new(
        "copy_list_gfx1201_v1.s",
        "Project-owned gfx1201 list of flat copies: up to seven ranges in one dispatch, each a destination, a source and a count of dwordx4 quads, a range's workgroups copying it with the flat copy's own body, so a tensor group's slices reach every peer in one dispatch.",
    );
    out.comment(&format!(
        "s2 ranges (at most {LIST_RANGES}), s3 workgroups a range; the ranges from 0x8, \
         {LIST_RANGE_BYTES} bytes each"
    ));
    out.line("s_load_dwordx2 s[2:3], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment(
        "the workgroup identifier this dispatch put in ttmp9, then its range: whole ranges",
    );
    out.comment("of workgroups subtracted, the range's arguments twenty-four bytes on each time");
    out.line("s_mov_b32 s9, ttmp9");
    out.line(&format!("s_mov_b32 s11, {LIST_FIRST:#x}"));
    out.label(".Lrange");
    out.line("s_cmp_lt_u32 s9, s3");
    out.line("s_cbranch_scc1 .Lfound");
    out.line("s_sub_u32 s9, s9, s3");
    out.line(&format!("s_add_u32 s11, s11, {LIST_RANGE_BYTES}"));
    out.line("s_branch .Lrange");
    out.label(".Lfound");
    out.comment("s[4:5] destination, s[6:7] source, s8 quads of sixteen bytes");
    out.line("s_load_dwordx4 s[4:7], s[0:1], s11");
    out.line("s_add_u32 s11, s11, 16");
    out.line("s_load_dword s8, s[0:1], s11");
    out.line("s_waitcnt lgkmcnt(0)");
    body(&mut out, UNROLL);
    out.finish()
}

/// **A window of columns of every row** (OLMoE's split cache on a tensor group): workgroup `r` copies `s8` quads of
/// sixteen bytes from row `r` of the source (`s[6:7] + r · s9`) to row `r` of the destination (`s[4:5] + r · s10`),
/// a thread a quad, at most [`THREADS`] a row. The rows from `s11` on go to a second destination, `s[12:13]`, from its
/// row zero, so one dispatch takes a query's and a key's columns out of two whole rows standing one after the other.
/// It reduces nothing: a card takes its key heads' columns of a whole normalized query and key row, compact, as the
/// heads it attends.
pub fn write_columns() -> String {
    let mut out = Source::new(
        "copy_columns_gfx1201_v1.s",
        "Project-owned gfx1201 column copy: a workgroup a row, a thread a dwordx4 quad of the row's window, the source and destination rows at strides of their own, the rows past a split to a second destination, so a tensor group's card takes its heads' columns of a whole query and key row compact in one dispatch.",
    );
    out.comment("s[4:5] destination, s[6:7] source, s8 quads a row, s9 source row bytes, s10 destination row bytes,");
    out.comment("s11 the first row of the second destination, s[12:13] the second destination");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the workgroup identifier this dispatch put in ttmp9: the row");
    out.line("s_mov_b32 s16, ttmp9");
    out.line("s_mul_i32 s14, s16, s9");
    out.comment("a row past the split lands in the second destination, at its own row there");
    out.line("s_cmp_ge_u32 s16, s11");
    out.line("s_cbranch_scc0 .Lfirst");
    out.line("s_sub_u32 s16, s16, s11");
    out.line("s_mov_b64 s[4:5], s[12:13]");
    out.label(".Lfirst");
    out.line("s_mul_i32 s15, s16, s10");
    out.line("v_cmp_gt_u32 vcc_lo, s8, v0");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line(&format!(
        "v_lshlrev_b32 v1, {}, v0",
        BYTES_PER_QUAD.trailing_zeros()
    ));
    out.line("v_add_u32 v2, s14, v1");
    out.line("v_add_u32 v3, s15, v1");
    out.line("global_load_dwordx4 v[4:7], v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("global_store_dwordx4 v3, v[4:7], s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// **The flat copy's body**: workgroup `s9` of the range `s[4:5]` ← `s[6:7]` of `s8` quads.
fn body(out: &mut Source, unroll: usize) {
    let quads_per_group = THREADS * unroll;
    out.line(&format!("s_mul_i32 s10, s9, {quads_per_group}"));
    out.line("v_add_u32 v1, s10, v0");
    out.comment(&format!(
        "{unroll} loads are issued before the first is waited on, which is what fills the memory"
    ));
    out.comment("pipeline; one load per thread leaves a wave stalled for a whole round trip");
    // **Where the data registers start, and why it is computed rather than written.**
    //
    // Every slot needs a quad index and a byte address — two registers — and four more for the
    // `dwordx4` it loads. Writing the data base as a literal `16` was correct up to seven slots and
    // silently wrong at eight: slot seven's quad register *is* `v16`, so the eighth load overwrote
    // the first slot's address arithmetic and the dispatch faulted at a wrapped offset. The sweep
    // that found it is in `evidence/TF-P02-020/`; the repair is that this base is derived from the
    // depth rather than assumed to be past it.
    let data_base = 2 + unroll * 2;
    // The address of every slot first, so the loads issue back to back with nothing between them.
    for slot in 0..unroll {
        let quad = 2 + slot * 2;
        let address = 3 + slot * 2;
        out.line(&format!("v_add_u32 v{quad}, {}, v1", slot * THREADS));
        out.line(&format!(
            "v_lshlrev_b32 v{address}, {}, v{quad}",
            BYTES_PER_QUAD.trailing_zeros()
        ));
    }
    for slot in 0..unroll {
        let quad = 2 + slot * 2;
        let address = 3 + slot * 2;
        let data = data_base + slot * 4;
        out.comment("a quad past the end is a lane that does nothing, not a store past the buffer");
        out.line(&format!("v_cmp_lt_u32 vcc_lo, v{quad}, s8"));
        out.line(&format!("s_and_saveexec_b32 s{}, vcc_lo", 12 + slot));
        out.line(&format!(
            "global_load_dwordx4 v[{data}:{}], v{address}, s[6:7]",
            data + 3
        ));
        out.line(&format!("s_mov_b32 exec_lo, s{}", 12 + slot));
    }
    for slot in 0..unroll {
        let quad = 2 + slot * 2;
        let address = 3 + slot * 2;
        let data = data_base + slot * 4;
        // The slot's own load is the one this waits for: everything issued after it may still be
        // outstanding, which is the whole point of issuing them first.
        out.line(&format!("s_waitcnt vmcnt({})", unroll - 1 - slot));
        out.line(&format!("v_cmp_lt_u32 vcc_lo, v{quad}, s8"));
        out.line(&format!("s_and_saveexec_b32 s{}, vcc_lo", 12 + slot));
        out.line(&format!(
            "global_store_dwordx4 v{address}, v[{data}:{}], s[4:5]",
            data + 3
        ));
        out.line(&format!("s_mov_b32 exec_lo, s{}", 12 + slot));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
}
