// =============================================================================
// File: block_reach.rs
// Description: How a pool's programs turn a block-table entry into the block's bytes (32 bits, or a 64-bit sum), and so how many blocks of an arena they reach and the most bytes a pool of a shape can reach (ABI 74's `most_pool_bytes`): every backend cuts its pool to it. Moved from AMD's dense engine and placement.
// Example: let blocks = BlockOffset::Bits32.addressable_blocks(&[key_block_bytes, value_block_bytes]);
// =============================================================================

use tenta_cache::BlockTable;

/// **How a pool's programs turn a block-table entry into the block's bytes** (2026-12-06), and so how many blocks of
/// an arena they reach: the pool is cut to it, so no entry a program cannot address is ever handed out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockOffset {
    /// `entry · block bytes` in one 32-bit word, added to the arena's base: `2^32 / block bytes` blocks, a plane's block
    /// its own (AMD's Bielik, Qwen and OLMoE programs, kernel-forge's `s_lshl_b32`/`s_mul_i32` of an entry).
    Bits32,
    /// a 64-bit sum of the arena's base and the block's bytes: the table's own reach (AMD's Gemma 4 tiled attention,
    /// `attention_flash_wide`'s `far` tile, and its pool write, `norm_pool`).
    Bits64,
}

impl BlockOffset {
    /// The blocks the programs address over planes whose blocks are `per_block` bytes, at most the table's ceiling.
    #[must_use]
    pub fn addressable_blocks(self, per_block: &[u64]) -> usize {
        let table = BlockTable::MOST_ADDRESSABLE_BLOCKS;
        match self {
            Self::Bits64 => table,
            Self::Bits32 => per_block
                .iter()
                .filter(|bytes| **bytes > 0)
                .map(|bytes| usize::try_from((1_u64 << 32) / bytes).unwrap_or(usize::MAX))
                .fold(table, usize::min),
        }
    }
}

/// **The most bytes a pool reaches** (ABI 74): the blocks the table addresses (`BlockTable::MOST_ADDRESSABLE_BLOCKS`)
/// and its programs reach (`offset` over planes of `plane_blocks` bytes a block: a 32-bit block offset reaches `2^32`
/// bytes of an arena) at `table_block` bytes, a table block's over every cache layer, both halves. A host prices a pool
/// no larger: a pool cut at the table's reach holds no claim past it, and the bytes past it were the ledger's alone,
/// kept from the card's other accounts.
#[must_use]
pub fn table_reach(offset: BlockOffset, plane_blocks: &[u64], table_block: u64) -> u64 {
    (offset.addressable_blocks(plane_blocks) as u64).saturating_mul(table_block)
}

#[cfg(test)]
mod tests {
    use super::{BlockOffset, table_reach};
    use tenta_cache::BlockTable;

    /// **What each block offset reaches**: the table's ceiling for a 64-bit sum; `2^32` bytes of an arena for a 32-bit
    /// product, the narrowest plane's, never past the ceiling; and a pool's reach is those blocks at the table block's
    /// bytes.
    ///
    /// **Mutation caught:** a 32-bit reach over the widest plane, one past the table's ceiling, or a 64-bit reach of
    /// `2^32` bytes.
    #[test]
    fn a_block_offset_reaches_the_table_or_four_gib_of_an_arena() {
        let ceiling = BlockTable::MOST_ADDRESSABLE_BLOCKS;
        assert_eq!(
            BlockOffset::Bits64.addressable_blocks(&[65_536, 65_536]),
            ceiling
        );
        assert_eq!(
            BlockOffset::Bits32.addressable_blocks(&[65_536, 65_536]),
            65_536
        );
        assert_eq!(BlockOffset::Bits32.addressable_blocks(&[131_072]), 32_768);
        assert_eq!(
            BlockOffset::Bits32.addressable_blocks(&[65_536, 131_072]),
            32_768
        );
        assert_eq!(
            BlockOffset::Bits32.addressable_blocks(&[32_768, 16_384]),
            ceiling
        );
        assert_eq!(BlockOffset::Bits32.addressable_blocks(&[0]), ceiling);
        assert_eq!(
            table_reach(BlockOffset::Bits32, &[65_536], 262_144),
            65_536 * 262_144
        );
        assert_eq!(
            table_reach(BlockOffset::Bits64, &[65_536], 262_144),
            ceiling as u64 * 262_144
        );
    }
}
