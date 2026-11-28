// =============================================================================
// File: split.rs
// Description: The host side of tensor-parallel weight shards (ADR-0048, ADR-0049): the steps of
//              an interleaved or row-major plane one rank keeps when the contraction is split, and
//              the rows a rank keeps when the output features are split, every share cut by the
//              partition core's floor rule for any number of cards.
// Example: let steps = rank_steps(17_408, 1, 3)?; let shard = contraction_share(&plane, 5_120, 17_408, 144, steps)?;
// =============================================================================

//! An interleaved plane (ADR-0016) stores a row at `group * steps * 32 * block + step * 32 * block +
//! row_in_group * block`: groups of thirty-two rows, then the contraction's blocks of 256 columns,
//! then the rows of the group. So two splits exist and they differ in cost:
//!
//! - **Output features (rows)**: a rank's share of the groups is one contiguous run of the plane.
//!   No bytes move; the card reads from an offset. [`row_run`] answers the run.
//! - **Contraction (columns)**: a rank's share of the steps of every group is a strided run of the
//!   plane. A product reads the steps of a group one after another at a stride it derives from its
//!   own column count, so the share is repacked into a plane of its own, as wide as its steps.
//!   [`contraction_share`] builds it.
//!
//! **Which share a rank holds is not decided here.** Rule 1 of ADR-0049 — rank `r` of `N` holds
//! units `[floor(r·U/N), floor((r+1)·U/N))` — is the partition core's
//! (`tenta_tensor_parallel::partition`); [`rank_steps`], [`feed_forward_rows`] and [`tile_rows`]
//! read it, and for two cards and an even unit count it is the halves the pair has always cut.

use crate::kernels::resident::{Kind, Plane};
use std::io;
use std::ops::Range;
use tenta_tensor_parallel::residency::{PlaneClass, ShardTensor};

/// Rows of one interleaved group (ADR-0016).
pub const GROUP_ROWS: usize = 32;

/// Columns of one super-block, the unit a contraction is split on.
pub const BLOCK_COLUMNS: usize = 256;

/// **A plane as the residency rule reads it** (`tenta_tensor_parallel::residency`): where it is,
/// what it occupies, its rows and columns, its class and whether it is interleaved. Both engines'
/// shards are read through it (ADR-0049 slices S24-4 and S24-5).
#[must_use]
pub fn shard_tensor(plane: &Plane) -> ShardTensor {
    ShardTensor {
        offset: plane.offset,
        length: plane.bytes as u64,
        rows: plane.rows,
        columns: plane.columns,
        class: match plane.kind {
            Kind::Mxfp4 => PlaneClass::Mxfp4,
            Kind::Q8 => PlaneClass::Q8,
            Kind::Q4 => PlaneClass::Q4,
            Kind::Q6 => PlaneClass::Q6,
            Kind::Bf16 => PlaneClass::Bf16,
            Kind::Nvfp4 => PlaneClass::Nvfp4,
            Kind::Fp8 => PlaneClass::Fp8,
            _ => PlaneClass::Other,
        },
        interleaved: plane.group_shift != 0,
    }
}

fn refused(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// The bytes of one group of an interleaved plane: thirty-two rows of `steps` blocks.
#[must_use]
pub const fn group_bytes(steps: usize, block_bytes: usize) -> usize {
    GROUP_ROWS * steps * block_bytes
}

/// **The contiguous run of an interleaved plane that holds rows `first..first + rows`**: its start
/// and its length in bytes. Both ends lie on whole groups of thirty-two rows, so the run is a whole
/// number of groups and the rows of it are the plane's rows, in order.
///
/// # Errors
///
/// Refused when an end cuts a group or the run leaves the plane.
pub fn row_run(
    plane_rows: usize,
    columns: usize,
    block_bytes: usize,
    first: usize,
    rows: usize,
) -> io::Result<(usize, usize)> {
    if columns == 0 || !columns.is_multiple_of(BLOCK_COLUMNS) {
        return Err(refused("a plane is whole blocks"));
    }
    if !first.is_multiple_of(GROUP_ROWS) || !rows.is_multiple_of(GROUP_ROWS) || rows == 0 {
        return Err(refused("a row run lies on whole groups of thirty-two rows"));
    }
    if first.checked_add(rows).is_none_or(|end| end > plane_rows) {
        return Err(refused("a row run leaves its plane"));
    }
    let group = group_bytes(columns / BLOCK_COLUMNS, block_bytes);
    Ok((first / GROUP_ROWS * group, rows / GROUP_ROWS * group))
}

/// **The contraction steps rank `rank` of `ranks` holds of a product `columns` wide**: rule 1 of
/// ADR-0049 over the product's 256-column steps, `[floor(r·S/N), floor((r+1)·S/N))`. For two cards
/// it is the halves the pair has always cut, and an odd step count is refused as it always was
/// ([`tenta_tensor_parallel::partition::pair_runs_today`]). Every share of a group of 2, 4 or 8 is
/// a whole subtree of the canonical depth's leaves (ADR-0049 S24-3).
///
/// # Errors
///
/// Refused for a contraction that is not whole steps, a group the partition core refuses (fewer
/// steps than cards, no cards, a rank outside the group), or a pair over an odd step count.
pub fn rank_steps(columns: usize, rank: usize, ranks: usize) -> io::Result<Range<usize>> {
    if columns == 0 || !columns.is_multiple_of(BLOCK_COLUMNS) {
        return Err(refused("a contraction is whole blocks"));
    }
    let steps = columns / BLOCK_COLUMNS;
    share_of(
        tenta_tensor_parallel::partition::floor_partition(steps, ranks),
        rank,
        || format!("{steps} contraction blocks do not divide between {ranks} cards"),
    )
}

/// **The rows of a feed-forward's gate and up products rank `rank` of `ranks` computes**, which are
/// also the contraction columns of its down product: rule 1 over units of `lcm(row_tile, 256)` rows
/// (`tenta_tensor_parallel::partition::feed_forward_shares`), so a card's gate and up rows are whole
/// tiles of their products and its down columns whole steps. A pair is refused an odd unit count,
/// whose down product is an odd step count, as it always was.
///
/// # Errors
///
/// Refused when the width is not whole units or does not give every card one, or a pair's units
/// do not halve.
pub fn feed_forward_rows(
    width: usize,
    row_tile: usize,
    rank: usize,
    ranks: usize,
) -> io::Result<Range<usize>> {
    share_of(
        tenta_tensor_parallel::partition::feed_forward_shares(width, row_tile, ranks),
        rank,
        || {
            format!(
                "{} contraction blocks do not divide between {ranks} cards",
                width / BLOCK_COLUMNS
            )
        },
    )
}

/// **The rows of a row-split product of whole tiles rank `rank` of `ranks` computes** (the
/// vocabulary head): rule 1 over `ceil(rows / tile)` tiles, the last clipped to `rows`
/// (`tenta_tensor_parallel::partition::row_tile_shares`). A pair is refused rows that do not
/// halve into whole tiles, as it always was.
///
/// # Errors
///
/// Refused for no rows or tile, fewer tiles than cards, or a pair's rows that do not halve.
pub fn tile_rows(rows: usize, tile: usize, rank: usize, ranks: usize) -> io::Result<Range<usize>> {
    share_of(
        tenta_tensor_parallel::partition::row_tile_shares(rows, tile, ranks),
        rank,
        || format!("{rows} rows do not halve into whole {tile}-row tiles"),
    )
}

/// The share `rank` holds of a partition the core answered, or its refusal as an I/O refusal; a
/// pair whose halves differ is refused with `pair`'s words.
fn share_of(
    shares: tenta_tensor_parallel::TensorParallelResult<Vec<Range<usize>>>,
    rank: usize,
    pair: impl FnOnce() -> String,
) -> io::Result<Range<usize>> {
    let shares = shares.map_err(|error| refused(error.to_string()))?;
    if !tenta_tensor_parallel::partition::pair_runs_today(&shares) {
        return Err(refused(pair()));
    }
    shares
        .get(rank)
        .cloned()
        .ok_or_else(|| refused("a shard rank lies outside its group"))
}

/// **The plane a card keeps when it holds contraction steps `steps` of an interleaved plane**:
/// every group of the plane restricted to those blocks, packed as a plane `steps.len() * 256` wide.
///
/// `plane` is the whole interleaved plane (`rows * columns / 256 * block_bytes` bytes). The result is
/// the plane a product of `rows` by `steps.len() * 256` reads.
///
/// # Errors
///
/// Refused when the plane's length is not what its geometry says, or the steps are empty or leave
/// the plane.
pub fn contraction_share(
    plane: &[u8],
    rows: usize,
    columns: usize,
    block_bytes: usize,
    steps: Range<usize>,
) -> io::Result<Vec<u8>> {
    if columns == 0 || !columns.is_multiple_of(BLOCK_COLUMNS) || !rows.is_multiple_of(GROUP_ROWS) {
        return Err(refused("a plane is whole groups of whole blocks"));
    }
    let whole_steps = columns / BLOCK_COLUMNS;
    if steps.is_empty() || steps.end > whole_steps {
        return Err(refused(format!(
            "contraction steps {steps:?} of a plane of {whole_steps}"
        )));
    }
    let groups = rows / GROUP_ROWS;
    let whole = group_bytes(whole_steps, block_bytes);
    if plane.len() != groups * whole {
        return Err(refused(format!(
            "a plane of {rows} rows by {columns} columns holds {} bytes, not {}",
            groups * whole,
            plane.len()
        )));
    }
    let skipped = group_bytes(steps.start, block_bytes);
    let kept = group_bytes(steps.len(), block_bytes);
    let mut out = Vec::with_capacity(groups * kept);
    for group in 0..groups {
        let start = group * whole + skipped;
        out.extend_from_slice(&plane[start..start + kept]);
    }
    Ok(out)
}

/// **The contiguous run of a row-major plane that holds rows `first..first + rows`**: a row-major
/// plane stores row after row, `columns / 256` blocks each.
///
/// # Errors
///
/// Refused when the run is empty or leaves its plane, or the plane is not whole blocks.
pub fn row_run_row_major(
    plane_rows: usize,
    columns: usize,
    block_bytes: usize,
    first: usize,
    rows: usize,
) -> io::Result<(usize, usize)> {
    if columns == 0 || !columns.is_multiple_of(BLOCK_COLUMNS) {
        return Err(refused(
            "a row-major plane divides into whole rows of whole blocks",
        ));
    }
    if rows == 0 || first.checked_add(rows).is_none_or(|end| end > plane_rows) {
        return Err(refused("a row run leaves its plane"));
    }
    let row_bytes = columns / BLOCK_COLUMNS * block_bytes;
    Ok((first * row_bytes, rows * row_bytes))
}

/// **The plane a card keeps when it holds contraction steps `steps` of a row-major plane**: every
/// row restricted to those blocks, packed as row-major rows `steps.len() * 256` wide.
///
/// # Errors
///
/// Refused when the plane's length is not what its geometry says, or the steps are empty or leave
/// a row.
pub fn contraction_share_row_major(
    plane: &[u8],
    rows: usize,
    columns: usize,
    block_bytes: usize,
    steps: Range<usize>,
) -> io::Result<Vec<u8>> {
    if columns == 0 || !columns.is_multiple_of(BLOCK_COLUMNS) {
        return Err(refused("a plane is whole blocks"));
    }
    let whole_steps = columns / BLOCK_COLUMNS;
    if steps.is_empty() || steps.end > whole_steps {
        return Err(refused(format!(
            "contraction steps {steps:?} of a row of {whole_steps}"
        )));
    }
    let row_bytes = whole_steps * block_bytes;
    if plane.len() != rows * row_bytes {
        return Err(refused(format!(
            "a plane of {rows} rows by {columns} columns holds {} bytes, not {}",
            rows * row_bytes,
            plane.len()
        )));
    }
    let skipped = steps.start * block_bytes;
    let kept = steps.len() * block_bytes;
    let mut out = Vec::with_capacity(rows * kept);
    for row in 0..rows {
        let start = row * row_bytes + skipped;
        out.extend_from_slice(&plane[start..start + kept]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ADR-0016's address of a row's block, written out again here so the repack is held to the
    /// formula and not to its own reading of it.
    fn address(row: usize, step: usize, steps: usize, block: usize) -> usize {
        (row / 32) * steps * 32 * block + step * 32 * block + (row % 32) * block
    }

    /// A plane whose every block carries its own (row, step) in its bytes.
    fn marked(rows: usize, steps: usize, block: usize) -> Vec<u8> {
        let mut plane = vec![0u8; rows * steps * block];
        for row in 0..rows {
            for step in 0..steps {
                let at = address(row, step, steps, block);
                for (i, byte) in plane[at..at + block].iter_mut().enumerate() {
                    *byte = ((row * 31 + step * 7 + i) % 251) as u8;
                }
            }
        }
        plane
    }

    /// **The pair's halves as main cut and refused them** (`contraction_half`, `row_half` before
    /// ADR-0049 S24-1), copied here as the oracle the pair is held to.
    fn main_contraction_half(steps: usize, rank: usize) -> Option<std::ops::Range<usize>> {
        (rank < 2 && steps.is_multiple_of(2))
            .then(|| rank * (steps / 2)..rank * (steps / 2) + steps / 2)
    }

    /// **For two cards the shares are the halves the pair has always cut, and what main refused
    /// stays refused** (ADR-0049 S24-1: `N = 2` shards byte for byte today's), odd step and unit
    /// counts included, with main's words.
    ///
    /// **Mutation caught:** the pair rule dropped (an odd count splits unevenly), the floor bound
    /// taken as `ceil`, or the ranks swapped.
    #[test]
    fn two_cards_hold_the_halves_the_pair_always_cut() {
        for steps in 1..=80 {
            for rank in 0..2 {
                let ours = rank_steps(steps * BLOCK_COLUMNS, rank, 2).ok();
                assert_eq!(
                    ours,
                    main_contraction_half(steps, rank),
                    "{steps} steps rank {rank}"
                );
            }
        }
        let refusal = rank_steps(43 * 256, 0, 2).unwrap_err().to_string();
        assert_eq!(
            refusal,
            "43 contraction blocks do not divide between 2 cards"
        );
        // feed-forwards: Qwen 3.8's MXFP4 (128-row tiles), Bielik's Q4_K and an 18,944-wide one
        // (32-row groups) halve; Llama 7B's 11,008 (43 steps) did not on main and does not here
        for (width, tile, halves) in [
            (17_408, 128, true),
            (14_336, 32, true),
            (18_944, 32, true),
            (11_008, 32, false),
        ] {
            for rank in 0..2 {
                let ours = feed_forward_rows(width, tile, rank, 2).ok();
                let main = halves.then(|| rank * width / 2..(rank + 1) * width / 2);
                assert_eq!(ours, main, "{width} rows rank {rank}");
            }
        }
        // the BF16 head of 248,320 rows halves into whole 128-row tiles; 151,936 rows did not
        assert_eq!(tile_rows(248_320, 128, 0, 2).unwrap(), 0..124_160);
        assert_eq!(tile_rows(248_320, 128, 1, 2).unwrap(), 124_160..248_320);
        assert!(tile_rows(151_936, 128, 0, 2).is_err());
        assert!(
            tile_rows(151_936, 32, 1, 2).is_ok(),
            "4,748 groups of 32 halve"
        );
    }

    /// **Every rank's share for more than two cards is the floor rule's**, against numbers written
    /// out by hand: 68 steps over three cards are 22, 23 and 23; 23 over four 5, 6, 6 and 6; 43
    /// over eight 5, 5, 6, 5, 5, 6, 5 and 6; and Qwen 3.8's 17,408-row feed-forward over three
    /// cards is 22, 23 and 23 units of 256 rows.
    #[test]
    fn shares_past_the_pair_are_the_floor_rules() {
        let shares = |columns: usize, ranks: usize| -> Vec<std::ops::Range<usize>> {
            (0..ranks)
                .map(|rank| rank_steps(columns, rank, ranks).unwrap())
                .collect()
        };
        assert_eq!(shares(68 * 256, 3), [0..22, 22..45, 45..68]);
        assert_eq!(shares(23 * 256, 4), [0..5, 5..11, 11..17, 17..23]);
        assert_eq!(
            shares(43 * 256, 8),
            [0..5, 5..10, 10..16, 16..21, 21..26, 26..32, 32..37, 37..43]
        );
        assert_eq!(shares(5 * 256, 5), [0..1, 1..2, 2..3, 3..4, 4..5]);
        let rows: Vec<_> = (0..3)
            .map(|rank| feed_forward_rows(17_408, 128, rank, 3).unwrap())
            .collect();
        assert_eq!(rows, [0..5_632, 5_632..11_520, 11_520..17_408]);
        assert!(rank_steps(256 * 3, 3, 3).is_err(), "rank past the group");
        assert!(rank_steps(256 * 3, 0, 4).is_err(), "fewer steps than cards");
        assert!(rank_steps(300, 0, 2).is_err(), "not whole steps");
    }

    /// **Every block of a contraction share is the block the whole plane holds at the same row and
    /// its share of the steps**, for every rank of groups of one to five cards and the two block
    /// sizes the engine's Q4 and Q6 planes use, and the shares together hold every byte once.
    /// Mutation: keep the wrong share, or drop the group stride, and a block is another's.
    #[test]
    fn a_contraction_share_holds_the_blocks_of_its_steps() {
        for block in [144, 210] {
            // ten steps: halves for a pair, a remainder for three and four
            let (rows, steps) = (96, 10);
            let plane = marked(rows, steps, block);
            for ranks in 1..=5 {
                let mut seen = Vec::new();
                for rank in 0..ranks {
                    let share = rank_steps(steps * 256, rank, ranks).unwrap();
                    let cut =
                        contraction_share(&plane, rows, steps * 256, block, share.clone()).unwrap();
                    assert_eq!(cut.len(), plane.len() / steps * share.len());
                    for row in 0..rows {
                        for local in 0..share.len() {
                            let from = address(row, share.start + local, steps, block);
                            let to = address(row, local, share.len(), block);
                            assert_eq!(
                                cut[to..to + block],
                                plane[from..from + block],
                                "block {block} row {row} step {local} rank {rank} of {ranks}"
                            );
                        }
                    }
                    seen.extend_from_slice(&cut);
                }
                let mut all = plane.clone();
                seen.sort_unstable();
                all.sort_unstable();
                assert_eq!(seen, all, "{ranks} cards cover the plane once");
            }
        }
    }

    /// **A row run is the bytes of its groups**, at the offset the plane's formula gives.
    #[test]
    fn a_row_run_is_the_bytes_of_its_groups() {
        let (rows, steps, block) = (256, 3, 144);
        let plane = marked(rows, steps, block);
        // rows 64..160 are groups 2..5: one contiguous run, and each row of it is where the
        // formula puts it, counted from the run's own start
        let (start, length) = row_run(rows, steps * BLOCK_COLUMNS, block, 64, 96).expect("a run");
        assert_eq!(length, 3 * group_bytes(steps, block));
        let run = &plane[start..start + length];
        for row in 0..96 {
            for step in 0..steps {
                let whole = address(64 + row, step, steps, block);
                let mine = address(row, step, steps, block);
                assert_eq!(
                    plane[whole..whole + block],
                    run[mine..mine + block],
                    "row {row} step {step}"
                );
            }
        }
        assert!(row_run(rows, steps * BLOCK_COLUMNS, block, 16, 32).is_err());
        assert!(row_run(rows, steps * BLOCK_COLUMNS, block, 32, 40).is_err());
        assert!(row_run(rows, steps * BLOCK_COLUMNS, block, 224, 64).is_err());
        assert!(row_run(rows, steps * BLOCK_COLUMNS, block, 0, 0).is_err());
    }

    /// Shares that would hand a card a part of a group or a block, or nothing, are refused by name.
    #[test]
    fn shares_that_cut_a_group_or_a_block_are_refused() {
        let plane = marked(96, 3, 144);
        assert!(contraction_share(&plane, 96, 3 * 256, 144, 1..1).is_err());
        assert!(contraction_share(&plane, 96, 3 * 256, 144, 2..4).is_err());
        assert!(contraction_share(&plane[1..], 96, 3 * 256, 144, 0..1).is_err());
        assert!(contraction_share(&plane, 95, 3 * 256, 144, 0..1).is_err());
    }

    /// **A row-major contraction share holds, row by row, the blocks of its steps**, and a
    /// row-major row run is the run of its rows, for every rank of groups of one to four.
    #[test]
    fn row_major_shares_hold_their_rows_and_their_steps() {
        let (rows, steps, block) = (8, 6, 144);
        let mut plane = vec![0u8; rows * steps * block];
        for (i, byte) in plane.iter_mut().enumerate() {
            *byte = (i % 251) as u8;
        }
        let at = |row: usize, step: usize, steps: usize| (row * steps + step) * block;
        for ranks in 1..=4 {
            for rank in 0..ranks {
                let share = rank_steps(steps * 256, rank, ranks).unwrap();
                let cut =
                    contraction_share_row_major(&plane, rows, steps * 256, block, share.clone())
                        .unwrap();
                assert_eq!(cut.len(), rows * share.len() * block);
                for row in 0..rows {
                    for local in 0..share.len() {
                        let from = at(row, share.start + local, steps);
                        let to = at(row, local, share.len());
                        assert_eq!(cut[to..to + block], plane[from..from + block]);
                    }
                }
            }
        }
        for rank in 0..2 {
            let (start, length) =
                row_run_row_major(rows, steps * 256, block, rank * rows / 2, rows / 2).unwrap();
            assert_eq!(
                (start, length),
                (rank * rows / 2 * steps * block, plane.len() / 2)
            );
        }
        assert!(contraction_share_row_major(&plane, rows, 5 * 256, block, 0..2).is_err());
        assert!(row_run_row_major(rows, steps * 256, block, 7, 2).is_err());
        assert!(row_run_row_major(rows, steps * 256, block, 0, 0).is_err());
    }
}
