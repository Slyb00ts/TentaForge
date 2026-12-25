// =============================================================================
// File: turned.rs
// Description: The banks of a Nano load whose rows are turned by columns on their way to the cards.
// Example: let mut banks = TurnedBanks::of(&manifest, &layout)?; banks.write(at, &bytes, |at, tiles| send(at, tiles))?;
// =============================================================================

//! The experts' down matrices stand behind the activation, which leaves most of their columns without a value. Where they
//! are stored as MXFP4, a load may turn them ([`tenta_execution_artifact::turn_mxfp4_tiles`]) behind the check of the
//! file's bytes. A tensor's writes ascend, so a tile goes to its card as soon as its rows are whole.

use super::NanoRankLayout;
use crate::TensorParallelResult;
use std::collections::BTreeMap;
use tenta_execution_artifact::{
    COMPONENT_WEIGHTS, ExecutionManifest, LineOrder, turn_mxfp4_tiles, turned_tile_bytes,
};

/// The type of MXFP4 matrices in a GGUF file.
const MXFP4: u32 = 39;

/// Whether a load may turn the tensor `name` that is stored as `ggml_type`.
#[must_use]
pub fn nano_turns(name: &str, ggml_type: u32) -> bool {
    name.ends_with("ffn_down_exps.weight") && ggml_type == MXFP4
}

struct Bank {
    end: u64,
    columns: usize,
    /// The first byte that no write has brought, and the rows of the tile it belongs to.
    next: u64,
    rows: Vec<u8>,
}

/// The turned banks of a load by their first bytes in the weights.
#[derive(Default)]
pub(super) struct TurnedBanks {
    /// The order of their lines, none for a backend whose products read the rows.
    pub(super) order: Option<LineOrder>,
    banks: BTreeMap<u64, Bank>,
    tiles: Vec<u8>,
}

impl TurnedBanks {
    /// Every bank of the manifest that [`nano_turns`] names.
    pub(super) fn of(
        manifest: &ExecutionManifest,
        layout: &NanoRankLayout,
    ) -> TensorParallelResult<Self> {
        let mut banks = BTreeMap::new();
        for tensor in &manifest.tensors {
            if tensor.span != COMPONENT_WEIGHTS {
                continue;
            }
            let geometry = layout.geometry(tensor.span, tensor.offset)?;
            if nano_turns(&tensor.name, geometry.ggml_type) {
                let bank = Bank {
                    end: tensor.offset + tensor.length,
                    columns: geometry.columns as usize,
                    next: tensor.offset,
                    rows: Vec::new(),
                };
                banks.insert(tensor.offset, bank);
            }
        }
        Ok(Self {
            order: None,
            banks,
            tiles: Vec::new(),
        })
    }

    /// Take the weights from `at` on: hand them to `write`, or where they are a turned bank's, the tiles that they end.
    pub(super) fn write(
        &mut self,
        at: u64,
        bytes: &[u8],
        mut write: impl FnMut(u64, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        let before = self.banks.range_mut(..=at).next_back();
        let bank = before.filter(|(_, bank)| at < bank.end);
        let (Some(order), Some((_, bank))) = (self.order, bank) else {
            return write(at, bytes);
        };
        let end = at + bytes.len() as u64;
        if at != bank.next || end > bank.end {
            return Err("a turned Nano bank is written out of its order".into());
        }
        bank.next = end;
        let tile = turned_tile_bytes(bank.columns);
        let mut turn = |at: u64, rows: &[u8]| {
            self.tiles.resize(rows.len(), 0);
            turn_mxfp4_tiles(order, rows, bank.columns, &mut self.tiles)
                .map_err(|e| e.to_string())?;
            write(at, &self.tiles)
        };
        let mut from = at - bank.rows.len() as u64;
        let mut rest = bytes;
        if !bank.rows.is_empty() {
            let (own, behind) = rest.split_at((tile - bank.rows.len()).min(rest.len()));
            bank.rows.extend_from_slice(own);
            rest = behind;
            if bank.rows.len() < tile {
                return Ok(());
            }
            turn(from, &bank.rows)?;
            from += tile as u64;
            bank.rows.clear();
        }
        let (whole, behind) = rest.split_at(rest.len() / tile * tile);
        if !whole.is_empty() {
            turn(from, whole)?;
        }
        bank.rows.extend_from_slice(behind);
        Ok(())
    }

    /// Whether no bank waits for the rest of a tile.
    pub(super) fn is_whole(&self) -> bool {
        self.banks.values().all(|bank| bank.rows.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bank that lies between other weights has the tiles of the whole matrix wherever its writes are cut and whatever is
    /// written between them, and the other weights go through as they are.
    #[test]
    fn a_bank_is_turned_wherever_its_writes_are_cut() {
        let order = LineOrder::Strided;
        let (columns, tiles, first) = (32, 5, 1000_u64);
        let tile = turned_tile_bytes(columns);
        let rows: Vec<u8> = (0..tiles * tile).map(|i| (i * i / 7 % 251) as u8).collect();
        let mut whole = vec![0; rows.len()];
        turn_mxfp4_tiles(order, &rows, columns, &mut whole).unwrap();
        let banks = || {
            let bank = Bank {
                end: first + rows.len() as u64,
                columns,
                next: first,
                rows: Vec::new(),
            };
            TurnedBanks {
                order: Some(order),
                banks: BTreeMap::from([(first, bank)]),
                tiles: Vec::new(),
            }
        };
        for cut in [1, tile - 1, tile, tile + 1, 2 * tile + 9, rows.len()] {
            let cut = if cut == 1 { 777 } else { cut };
            let mut banks = banks();
            let mut held = vec![0; first as usize + rows.len() + 100];
            let mut write = |at: u64, bytes: &[u8]| {
                held[at as usize..][..bytes.len()].copy_from_slice(bytes);
                Ok(())
            };
            banks.write(0, &[7; 1000], &mut write).unwrap();
            for (n, part) in rows.chunks(cut).enumerate() {
                banks
                    .write(first + (n * cut) as u64, part, &mut write)
                    .unwrap();
                let behind = first + rows.len() as u64;
                banks.write(behind, &[9; 100], &mut write).unwrap();
            }
            assert!(banks.is_whole());
            let (before, own) = held.split_at(first as usize);
            assert!(before.iter().all(|&b| b == 7) && own[rows.len()..].iter().all(|&b| b == 9));
            assert!(own[..rows.len()] == whole, "writes of {cut} bytes");
        }
        let mut out_of_order = banks();
        assert!(
            out_of_order
                .write(first + 1, &rows[1..9], |_, _| Ok(()))
                .is_err()
        );
        let mut short = banks();
        short.write(first, &rows[..9], |_, _| Ok(())).unwrap();
        assert!(!short.is_whole());
    }

    #[test]
    fn only_the_down_banks_of_one_type_are_turned() {
        assert!(nano_turns("blk.7.ffn_down_exps.weight", 39));
        assert!(!nano_turns("blk.7.ffn_down_exps.weight", 22));
        assert!(!nano_turns("blk.7.ffn_up_exps.weight", 39));
    }
}
