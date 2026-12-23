// =============================================================================
// File: nano_tables.rs
// Description: The lane tables of Nano's indexed matrices, one allocation a card.
// Example: let tables = LaneTables::bind(card, encodings(scope, rank)?, &mut left)?;
// =============================================================================

//! A table is a few KiB and an allocation of its own is priced at a whole granule, so a card holds the tables of all of its
//! matrices in one. Matrices of one encoding share a table whatever they belong to.

use super::{NanoScope, error, operators};
use crate::driver::{CLASS_GRANULE, Card, DeviceBuffer, DeviceView};
use crate::emitter::kernels::nano_product::product_table;
use crate::engine::EngineError;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

/// Where a table may start. No program reads more of one at once.
const ALIGN: usize = 256;

/// The table of one encoding.
#[derive(Clone)]
pub(super) struct LaneTable {
    memory: Arc<DeviceBuffer>,
    at: Range<usize>,
}

impl LaneTable {
    pub(super) fn len(&self) -> usize {
        self.at.len()
    }

    pub(super) fn view(&self) -> Result<DeviceView<'_>, EngineError> {
        Ok(self.memory.view(self.at.start, self.at.len())?)
    }
}

/// The tables of a card by encoding.
pub(super) struct LaneTables(BTreeMap<u32, LaneTable>);

/// The encodings whose tables the card of `rank` reads for the layers of its part. The first one owns every matrix but the
/// experts, and its word table takes one for `Q4_K` alone.
pub(super) fn encodings(scope: NanoScope<'_>, rank: usize) -> Result<BTreeSet<u32>, EngineError> {
    let mut codes = BTreeSet::new();
    for t in &scope.manifest.tensors {
        if !scope.holds(t.span, t.offset) {
            continue;
        }
        let shape = t.nano_row_geometry().map_err(error)?;
        let code = shape.ggml_type;
        let read = if t.name.ends_with("_exps.weight") {
            true
        } else if t.name == "token_embd.weight" {
            rank == 0 && code == 12
        } else {
            rank == 0 && !operators::gain(shape.rows, &t.name)
        };
        if read && (12..=23).contains(&code) {
            codes.insert(code);
        }
    }
    Ok(codes)
}

/// Where each table lies in the memory of a card.
type Places = BTreeMap<u32, Range<usize>>;

/// The tables of `codes` behind one another.
fn lay_out(codes: &BTreeSet<u32>) -> Result<(Vec<u8>, Places), EngineError> {
    let registry = tenta_quant::NumericRegistry::with_standard_formats().map_err(error)?;
    let mut bytes = Vec::new();
    let mut places = Places::new();
    for &code in codes {
        bytes.resize(bytes.len().next_multiple_of(ALIGN), 0);
        let start = bytes.len();
        bytes.extend(product_table(&registry, code).ok_or("missing Nano lane table")?);
        places.insert(code, start..bytes.len());
    }
    Ok((bytes, places))
}

/// Take the memory of the tables of `codes` off what a card has left.
pub(super) fn debit(codes: &BTreeSet<u32>, left: &mut u64) -> Result<(), EngineError> {
    let (bytes, _) = lay_out(codes)?;
    take(bytes.len(), left)
}

fn take(bytes: usize, left: &mut u64) -> Result<(), EngineError> {
    *left = left
        .checked_sub((bytes as u64).next_multiple_of(CLASS_GRANULE))
        .ok_or("insufficient Nano table room")?;
    Ok(())
}

impl LaneTables {
    /// Lay the tables of `codes` on a card that has `left` bytes for them.
    pub(super) fn bind(
        card: &Arc<Card>,
        codes: &BTreeSet<u32>,
        left: &mut u64,
    ) -> Result<Self, EngineError> {
        let (bytes, places) = lay_out(codes)?;
        take(bytes.len(), left)?;
        if bytes.is_empty() {
            return Ok(Self(BTreeMap::new()));
        }
        let memory = Arc::new(card.alloc(bytes.len())?);
        if !memory.address().is_multiple_of(ALIGN as u64) {
            return Err("unaligned Nano lane tables".into());
        }
        memory.write(&bytes)?;
        let table = |(code, at)| {
            let memory = Arc::clone(&memory);
            (code, LaneTable { memory, at })
        };
        Ok(Self(places.into_iter().map(table).collect()))
    }

    /// The table that a matrix of `code` binds, or nothing for an encoding without one.
    pub(super) fn of(&self, code: u32) -> Result<Option<LaneTable>, EngineError> {
        let table = self.0.get(&code).cloned();
        if table.is_none() && (12..=23).contains(&code) {
            return Err("missing Nano lane table".into());
        }
        Ok(table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every table keeps its bytes and starts aligned, and all of them share a granule.
    #[test]
    fn a_cards_tables_lie_behind_one_another() {
        let codes = BTreeSet::from([12, 13, 14, 16, 17, 18, 19, 21, 22, 23]);
        let (bytes, places) = lay_out(&codes).unwrap();
        assert!(places.keys().eq(&codes));
        let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
        let mut end = 0;
        for (code, at) in places {
            assert!(at.start >= end && at.start.is_multiple_of(ALIGN));
            assert_eq!(bytes[at.clone()], product_table(&registry, code).unwrap());
            end = at.end;
        }
        assert_eq!(end, bytes.len());
        let mut left = CLASS_GRANULE;
        debit(&codes, &mut left).unwrap();
        assert_eq!(left, 0);
        assert!(debit(&codes, &mut left).is_err());
        debit(&BTreeSet::new(), &mut left).unwrap();
        assert!(lay_out(&BTreeSet::from([8])).is_err());
    }
}
