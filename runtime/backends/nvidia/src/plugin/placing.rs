// =============================================================================
// File: placing.rs
// Description: A load's weights placed as they arrive: each write cut by the tensors it covers, each tensor's bytes
//              handed on in whole units of its transform, less than one unit carried between writes, and a write
//              ahead of its tensor's order held under the contract's bound (ADR-0013 amendment of 2026-12-06).
// Example: placing.write(offset, bytes, &mut |tensor, at, units| engine.place(tensor, at, units))?;
// =============================================================================

//! **The order a load's writes keep, and what a receiver carries.** `write_model_chunk`'s contract
//! (`tenta-device`'s doc, the ADR-0013 amendment of 2026-12-06) writes each tensor's bytes ascending, a write
//! beginning where its tensor's earlier writes ended, and lets a write span tensors and different tensors'
//! writes interleave. Every load transform of this backend is local to a unit of its tensor (a 32-row interleave
//! group, a 16-row tile, a source block, a row of a scale tail), so a tensor is placed unit by unit as it arrives
//! ([`run_of`] cuts a record in 32-row groups, which hold whole tiles and blocks):
//! [`Placing`] hands its placer whole units only, and carries the part of a unit a write ends inside until the
//! tensor's next write completes it.
//!
//! A write that begins past its tensor's written end breaks the host's promise; it is held aside until the gap
//! fills, at most [`ModelArtifactLoadCapabilityRepr::MOST_HELD_AHEAD_BYTES`] a load, and one past that is refused
//! before any effect. A write that reaches back into what its tensor already holds is refused the same way, as is
//! one that overlaps a piece held aside. Bytes outside every tensor (the alignment between tensors, which the
//! drafter's whole-image writes carry) are no tensor's and are dropped.

use std::collections::BTreeMap;
use tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT;
use tenta_device::plugin::repr::ModelArtifactLoadCapabilityRepr;
use tenta_execution_artifact::{INTERLEAVE_ROWS, ResidentMetadataSource};

/// **The runs of a load's weights**: every record of the weights span (`span`) with bytes, in record order.
///
/// # Errors
///
/// A record whose layout [`run_of`] cannot cut.
pub(crate) fn runs_of(
    sources: &[ResidentMetadataSource],
    span: u32,
) -> Result<Vec<TensorRun>, PlaceRefusal> {
    sources
        .iter()
        .enumerate()
        .filter(|(_, source)| source.destination_span == span && source.destination_length > 0)
        .map(|(index, source)| run_of(index, source))
        .collect()
}

/// **One record's run, cut in the units of its transform**:
/// - an interleaved record (group shift 5): its stored rows in 32-row groups, the unit of the un-interleave and of
///   every relayed step; an FP8 channel record's scale tail after them, `f32` by `f32`;
/// - a row-major record: whole 32-row groups, then its last rows as one unit (a group is two of the 16-row tiles of
///   this backend's K-quant and `f16` repacks, and one record of Gemma 4's `Q6_K` interleave, whose groups are 32 rows);
/// - a constant (one column of 4-byte values): value by value.
///
/// # Errors
///
/// A record whose length is not its rows of whole row bytes (and tail).
pub(crate) fn run_of(
    index: usize,
    source: &ResidentMetadataSource,
) -> Result<TensorRun, PlaceRefusal> {
    let bad = |why: &str| PlaceRefusal::Runs(format!("record {}: {why}", source.name));
    let rows = u64::from(source.destination_rows);
    let length = source.destination_length;
    if rows == 0 {
        return Err(bad("no rows"));
    }
    let interleaved = source.destination_group_shift == 5;
    let fp8 = source.destination_encoding == FP8_CHANNEL_RESIDENT;
    if fp8 && !interleaved {
        // the producer refuses one; its scale tail would otherwise be read as part of its rows
        return Err(bad("an FP8 channel record that is not interleaved"));
    }
    let tail = if fp8 { rows * 4 } else { 0 };
    let body = length
        .checked_sub(tail)
        .ok_or_else(|| bad("shorter than its scale tail"))?;
    if !body.is_multiple_of(rows) || body == 0 {
        return Err(bad("its length is not its rows of whole row bytes"));
    }
    let row_bytes = body / rows;
    let mut regions = Vec::with_capacity(3);
    if interleaved {
        if !rows.is_multiple_of(INTERLEAVE_ROWS as u64) {
            return Err(bad("interleaved rows are not whole groups"));
        }
        regions.push(UnitStretch {
            length: body,
            unit: INTERLEAVE_ROWS as u64 * row_bytes,
        });
        if tail > 0 {
            regions.push(UnitStretch {
                length: tail,
                unit: 4,
            });
        }
    } else if source.destination_columns == 1 && source.destination_block_bytes == 4 {
        regions.push(UnitStretch {
            length: body,
            unit: 4,
        });
    } else {
        let group = INTERLEAVE_ROWS as u64;
        let (groups, rest) = (rows / group, rows % group);
        if groups > 0 {
            regions.push(UnitStretch {
                length: groups * group * row_bytes,
                unit: group * row_bytes,
            });
        }
        if rest > 0 {
            regions.push(UnitStretch {
                length: rest * row_bytes,
                unit: rest * row_bytes,
            });
        }
    }
    Ok(TensorRun {
        source: index,
        start: source.destination_offset,
        regions,
    })
}

/// **One stretch of a tensor's destination bytes cut in whole units of its transform**: `length` is a whole number
/// of `unit`s, and no unit crosses into the next region (an FP8 record's steps, then its scale tail).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UnitStretch {
    pub(crate) length: u64,
    pub(crate) unit: u64,
}

/// **A tensor's place in the load's weights component**: the metadata record it is (`source`, its index in the
/// load's records), its first byte and its regions, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TensorRun {
    pub(crate) source: usize,
    pub(crate) start: u64,
    pub(crate) regions: Vec<UnitStretch>,
}

impl TensorRun {
    fn length(&self) -> u64 {
        self.regions.iter().map(|region| region.length).sum()
    }
}

/// **Why a write or a finish was refused**; every refusal of [`Placing::write`] comes before any effect.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PlaceRefusal {
    /// The runs overlap, are not whole units, or their ends overflow.
    Runs(String),
    /// The write reaches back into what its tensor holds or into a piece held aside.
    Overlap { tensor: usize, at: u64 },
    /// Holding the write aside would pass the contract's bound.
    PastBound { held: u64, write: u64 },
    /// The write's end overflows.
    Overflow,
    /// The load was sealed with a tensor short of its length or a piece still held aside.
    Incomplete {
        tensor: usize,
        written: u64,
        length: u64,
    },
}

impl std::fmt::Display for PlaceRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Runs(why) => write!(formatter, "the load's tensor runs are not placeable: {why}"),
            Self::Overlap { tensor, at } => write!(
                formatter,
                "a write reaches back into tensor {tensor} at {at}, which it already holds or holds aside"
            ),
            Self::PastBound { held, write } => write!(
                formatter,
                "a write of {write} bytes ahead of its tensor's order would hold {} bytes aside, past the bound of {} \
                 (a tensor's writes ascend)",
                held + write,
                ModelArtifactLoadCapabilityRepr::MOST_HELD_AHEAD_BYTES
            ),
            Self::Overflow => write!(formatter, "a write's end overflows"),
            Self::Incomplete {
                tensor,
                written,
                length,
            } => write!(
                formatter,
                "tensor {tensor} holds {written} of its {length} bytes at the seal"
            ),
        }
    }
}

impl std::error::Error for PlaceRefusal {}

/// **A write's failure**: the placing's own refusal, or the placer's error.
#[derive(Debug)]
pub(crate) enum PlaceError<E> {
    Refused(PlaceRefusal),
    Placer(E),
}

struct Tensor {
    run: TensorRun,
    length: u64,
    /// Bytes handed on or carried: where the tensor's next in-order write begins.
    written: u64,
    /// The start of a unit the last write ended inside, less than one unit.
    carry: Vec<u8>,
}

/// **What receives whole units**: `(tensor, at, units)`, tensor `tensor`'s bytes from `at`, whole units of one region.
pub(crate) type Placer<'a, E> = dyn FnMut(usize, u64, &[u8]) -> Result<(), E> + 'a;

/// **A load's weights placed as they arrive** (the module's doc).
pub(crate) struct Placing {
    /// Sorted by start, not overlapping.
    tensors: Vec<Tensor>,
    /// Pieces ahead of their tensor's order, by (tensor, offset within it).
    ahead: BTreeMap<(usize, u64), Vec<u8>>,
    held: u64,
    bound: u64,
}

/// One part of a write, inside one tensor.
struct Part {
    tensor: usize,
    at: u64,
    from: usize,
    to: usize,
}

impl Placing {
    /// **The placing of `runs`** under the contract's bound.
    pub(crate) fn new(runs: Vec<TensorRun>) -> Result<Self, PlaceRefusal> {
        Self::with_bound(runs, ModelArtifactLoadCapabilityRepr::MOST_HELD_AHEAD_BYTES)
    }

    fn with_bound(mut runs: Vec<TensorRun>, bound: u64) -> Result<Self, PlaceRefusal> {
        runs.sort_by_key(|run| run.start);
        let mut tensors = Vec::with_capacity(runs.len());
        let mut end = 0_u64;
        for run in runs {
            for region in &run.regions {
                if region.unit == 0 || !region.length.is_multiple_of(region.unit) {
                    return Err(PlaceRefusal::Runs(format!(
                        "a region of {} bytes is not whole units of {}",
                        region.length, region.unit
                    )));
                }
            }
            let length = run
                .regions
                .iter()
                .try_fold(0_u64, |sum, region| sum.checked_add(region.length))
                .ok_or_else(|| PlaceRefusal::Runs("a run's length overflows".to_owned()))?;
            if run.start < end {
                return Err(PlaceRefusal::Runs(format!(
                    "a run at {} overlaps the one before",
                    run.start
                )));
            }
            end = run
                .start
                .checked_add(length)
                .ok_or_else(|| PlaceRefusal::Runs("a run's end overflows".to_owned()))?;
            tensors.push(Tensor {
                run,
                length,
                written: 0,
                carry: Vec::new(),
            });
        }
        Ok(Self {
            tensors,
            ahead: BTreeMap::new(),
            held: 0,
            bound,
        })
    }

    /// **The tensors' runs in the order [`Self::write`]'s placer names them by index.**
    pub(crate) fn runs(&self) -> impl Iterator<Item = &TensorRun> {
        self.tensors.iter().map(|tensor| &tensor.run)
    }

    /// The bytes held aside now.
    pub(crate) const fn held(&self) -> u64 {
        self.held
    }

    /// **Places `bytes`, written at `offset` of the weights component.** `place(tensor, at, units)` receives whole
    /// units of one region of tensor `tensor` (its index in [`Self::runs`]), beginning `at` bytes into the tensor,
    /// in ascending order for each tensor. Every refusal comes before any call of `place`; a placer's error stops
    /// the write where it failed, and the load is then lost (as any failed placement is).
    pub(crate) fn write<E>(
        &mut self,
        offset: u64,
        bytes: &[u8],
        place: &mut Placer<'_, E>,
    ) -> Result<(), PlaceError<E>> {
        let parts = self
            .parts(offset, bytes.len())
            .map_err(PlaceError::Refused)?;
        let mut ahead = 0_u64;
        for part in &parts {
            let tensor = &self.tensors[part.tensor];
            let length = (part.to - part.from) as u64;
            if part.at < tensor.written {
                return Err(PlaceError::Refused(PlaceRefusal::Overlap {
                    tensor: part.tensor,
                    at: part.at,
                }));
            }
            if self.overlaps_aside(part.tensor, part.at, length) {
                return Err(PlaceError::Refused(PlaceRefusal::Overlap {
                    tensor: part.tensor,
                    at: part.at,
                }));
            }
            if part.at > tensor.written {
                ahead += length;
            }
        }
        if ahead > 0 && self.held.saturating_add(ahead) > self.bound {
            return Err(PlaceError::Refused(PlaceRefusal::PastBound {
                held: self.held,
                write: ahead,
            }));
        }
        for part in parts {
            let piece = &bytes[part.from..part.to];
            if part.at > self.tensors[part.tensor].written {
                self.held += piece.len() as u64;
                self.ahead.insert((part.tensor, part.at), piece.to_vec());
                continue;
            }
            self.feed(part.tensor, piece, place)
                .map_err(PlaceError::Placer)?;
            self.drain(part.tensor, place).map_err(PlaceError::Placer)?;
        }
        Ok(())
    }

    /// **Every tensor whole and nothing held aside**, at the seal.
    pub(crate) fn finish(&self) -> Result<(), PlaceRefusal> {
        for (index, tensor) in self.tensors.iter().enumerate() {
            if tensor.written != tensor.length || !tensor.carry.is_empty() {
                return Err(PlaceRefusal::Incomplete {
                    tensor: index,
                    written: tensor.written,
                    length: tensor.length,
                });
            }
        }
        // a piece held aside lies past its tensor's written end, so its tensor was found short above
        debug_assert!(self.ahead.is_empty());
        Ok(())
    }

    /// The write cut by the tensors it covers; bytes outside every tensor are left out.
    fn parts(&self, offset: u64, length: usize) -> Result<Vec<Part>, PlaceRefusal> {
        let end = offset
            .checked_add(length as u64)
            .ok_or(PlaceRefusal::Overflow)?;
        let first = self
            .tensors
            .partition_point(|tensor| tensor.run.start + tensor.length <= offset);
        let mut parts = Vec::new();
        for (index, tensor) in self.tensors.iter().enumerate().skip(first) {
            let (start, stop) = (tensor.run.start, tensor.run.start + tensor.length);
            if start >= end {
                break;
            }
            let (from, to) = (offset.max(start), end.min(stop));
            if from < to {
                parts.push(Part {
                    tensor: index,
                    at: from - start,
                    from: (from - offset) as usize,
                    to: (to - offset) as usize,
                });
            }
        }
        Ok(parts)
    }

    /// Whether `[at, at + length)` of tensor `tensor` meets a piece held aside: the last piece of that tensor that
    /// begins before the range's end reaches past its start.
    fn overlaps_aside(&self, tensor: usize, at: u64, length: u64) -> bool {
        self.ahead
            .range((tensor, 0)..(tensor, at + length))
            .next_back()
            .is_some_and(|((_, begins), piece)| begins + piece.len() as u64 > at)
    }

    /// Pieces held aside that now continue their tensor's order, fed in turn.
    fn drain<E>(&mut self, index: usize, place: &mut Placer<'_, E>) -> Result<(), E> {
        loop {
            let written = self.tensors[index].written;
            let Some(piece) = self.ahead.remove(&(index, written)) else {
                return Ok(());
            };
            self.held -= piece.len() as u64;
            self.feed(index, &piece, place)?;
        }
    }

    /// Bytes that continue tensor `index`'s order: whole units handed on, the rest carried.
    fn feed<E>(
        &mut self,
        index: usize,
        mut bytes: &[u8],
        place: &mut Placer<'_, E>,
    ) -> Result<(), E> {
        let tensor = &mut self.tensors[index];
        while !bytes.is_empty() {
            let (region_start, region) = region_at(&tensor.run, tensor.written);
            let unit = region.unit;
            let region_end = region_start + region.length;
            // the bytes of this region the write still holds
            let in_region = bytes.len().min((region_end - tensor.written) as usize);
            let (here, rest) = bytes.split_at(in_region);
            bytes = rest;
            let mut here = here;
            if !tensor.carry.is_empty() {
                let need = unit as usize - tensor.carry.len();
                let take = need.min(here.len());
                tensor.carry.extend_from_slice(&here[..take]);
                here = &here[take..];
                tensor.written += take as u64;
                if tensor.carry.len() == unit as usize {
                    let at = tensor.written - unit;
                    place(index, at, &tensor.carry)?;
                    tensor.carry.clear();
                    tensor.carry.shrink_to_fit();
                }
            }
            let whole = here.len() - here.len() % unit as usize;
            if whole > 0 {
                place(index, tensor.written, &here[..whole])?;
                tensor.written += whole as u64;
            }
            if whole < here.len() {
                tensor.carry.reserve_exact(unit as usize);
                tensor.carry.extend_from_slice(&here[whole..]);
                tensor.written += (here.len() - whole) as u64;
            }
        }
        Ok(())
    }
}

/// The region `at` lies in, and the region's first byte within the tensor.
fn region_at(run: &TensorRun, at: u64) -> (u64, UnitStretch) {
    let mut start = 0;
    for region in &run.regions {
        if at < start + region.length {
            return (start, *region);
        }
        start += region.length;
    }
    unreachable!("a feed stops at its tensor's end")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_core_types::encoding_code::MXFP4_RESIDENT;

    /// Three tensors with gaps between them: two of one region, one of steps then a scale tail.
    fn runs() -> Vec<TensorRun> {
        vec![
            TensorRun {
                source: 0,
                start: 0,
                regions: vec![UnitStretch {
                    length: 96,
                    unit: 32,
                }],
            },
            TensorRun {
                source: 0,
                start: 100,
                regions: vec![UnitStretch {
                    length: 60,
                    unit: 12,
                }],
            },
            TensorRun {
                source: 0,
                start: 200,
                regions: vec![
                    UnitStretch {
                        length: 48,
                        unit: 24,
                    },
                    UnitStretch { length: 8, unit: 4 },
                ],
            },
        ]
    }

    fn image() -> Vec<u8> {
        (0..256_u32).map(|value| (value * 7 + 3) as u8).collect()
    }

    /// The image as the placer sees it: each tensor's bytes, and every unit's boundaries respected.
    fn placed_by(
        placing: &mut Placing,
        writes: &[(u64, std::ops::Range<usize>)],
        image: &[u8],
    ) -> Vec<Vec<u8>> {
        let lengths: Vec<u64> = placing.runs().map(TensorRun::length).collect();
        let units: Vec<Vec<UnitStretch>> = placing.runs().map(|run| run.regions.clone()).collect();
        let mut out: Vec<Vec<u8>> = lengths
            .iter()
            .map(|length| vec![0; *length as usize])
            .collect();
        let mut cursor = vec![0_u64; lengths.len()];
        for (offset, range) in writes {
            placing
                .write::<()>(*offset, &image[range.clone()], &mut |tensor, at, bytes| {
                    assert_eq!(at, cursor[tensor], "tensor {tensor} placed in order");
                    let (start, region) = region_at(
                        &TensorRun {
                            source: tensor,
                            start: 0,
                            regions: units[tensor].clone(),
                        },
                        at,
                    );
                    assert_eq!((at - start) % region.unit, 0, "a unit's first byte");
                    assert_eq!(bytes.len() as u64 % region.unit, 0, "whole units");
                    assert!(
                        at + bytes.len() as u64 <= start + region.length,
                        "inside one region"
                    );
                    out[tensor][at as usize..][..bytes.len()].copy_from_slice(bytes);
                    cursor[tensor] += bytes.len() as u64;
                    Ok(())
                })
                .expect("a write the contract allows");
        }
        out
    }

    fn whole(image: &[u8]) -> Vec<Vec<u8>> {
        runs()
            .iter()
            .map(|run| image[run.start as usize..][..run.length() as usize].to_vec())
            .collect()
    }

    /// **Any cut of the writes places the same bytes in whole units**: every cut of a tensor-ascending image,
    /// writes spanning tensors and their gaps, and tensors interleaved, hand the placer each tensor's bytes in
    /// order, in whole units of the region they lie in, and the seal finds every tensor whole.
    ///
    /// **Mutation.** Hand on a carried unit at the write's offset rather than the unit's: the order assertion fails.
    #[test]
    fn any_cut_places_the_same_whole_units() {
        let image = image();
        for cut in [1_usize, 5, 7, 12, 31, 32, 33, 64, 100, 256] {
            let mut placing = Placing::new(runs()).expect("runs");
            let writes: Vec<(u64, std::ops::Range<usize>)> = (0..256)
                .step_by(cut)
                .map(|start| (start as u64, start..(start + cut).min(256)))
                .collect();
            assert_eq!(
                placing_whole(&mut placing, &writes, &image),
                whole(&image),
                "cut {cut}"
            );
        }
        // the tensors interleaved, each ascending
        let mut placing = Placing::new(runs()).expect("runs");
        let writes = [
            (200, 200..217),
            (0, 0..40),
            (100, 100..125),
            (217, 217..256),
            (40, 40..96),
            (125, 125..160),
        ];
        assert_eq!(placing_whole(&mut placing, &writes, &image), whole(&image));
    }

    fn placing_whole(
        placing: &mut Placing,
        writes: &[(u64, std::ops::Range<usize>)],
        image: &[u8],
    ) -> Vec<Vec<u8>> {
        let out = placed_by(placing, writes, image);
        placing.finish().expect("every tensor whole");
        assert_eq!(placing.held(), 0);
        out
    }

    /// **A write ahead of its order is held until the gap fills**, and the bytes come out as in order.
    ///
    /// **Mutation.** Drain only once after a feed: the second held piece stays aside and the seal refuses.
    #[test]
    fn a_write_ahead_is_held_until_its_gap_fills() {
        let image = image();
        let mut placing = Placing::new(runs()).expect("runs");
        let writes = [
            (64, 64..80),
            (80, 80..96),
            (0, 0..64),
            (100, 100..160),
            (200, 200..256),
        ];
        assert_eq!(placing_whole(&mut placing, &writes, &image), whole(&image));
    }

    /// **Refusals come before any effect**: past the bound, back into what a tensor holds, and over a piece held
    /// aside are refused with nothing placed or held; the load then completes as if they were never sent.
    ///
    /// **Mutation.** Hold the in-order part of a write before checking its ahead part against the bound: the
    /// refused write leaves bytes placed and the final image differs.
    #[test]
    fn refusals_have_no_effect() {
        let image = image();
        let mut placing = Placing::with_bound(runs(), 20).expect("runs");
        let placed = std::cell::Cell::new(0_usize);
        let mut count = |_: usize, _: u64, bytes: &[u8]| -> Result<(), ()> {
            placed.set(placed.get() + bytes.len());
            Ok(())
        };
        placing
            .write(70, &image[70..86], &mut count)
            .expect("16 ahead, under 20");
        // 40 ahead in tensor 1 and the first 6 of tensor 2 in order, together past the bound: nothing placed
        let refused = placing.write(120, &image[120..206], &mut count);
        assert!(matches!(
            refused,
            Err(PlaceError::Refused(PlaceRefusal::PastBound {
                held: 16,
                write: 40
            }))
        ));
        assert_eq!((placed.get(), placing.held()), (0, 16));
        // over the piece held aside
        let refused = placing.write(80, &image[80..90], &mut count);
        assert!(matches!(
            refused,
            Err(PlaceError::Refused(PlaceRefusal::Overlap {
                tensor: 0,
                at: 80
            }))
        ));
        assert_eq!((placed.get(), placing.held()), (0, 16));
        placing
            .write(0, &image[0..70], &mut count)
            .expect("the gap fills");
        assert_eq!(placing.held(), 0);
        // back into what tensor 0 holds
        let refused = placing.write(80, &image[80..90], &mut count);
        assert!(matches!(
            refused,
            Err(PlaceError::Refused(PlaceRefusal::Overlap {
                tensor: 0,
                at: 80
            }))
        ));
        placing
            .write(86, &image[86..256], &mut count)
            .expect("the rest in order");
        placing.finish().expect("whole");
        assert_eq!(placed.get(), 96 + 60 + 56);
    }

    /// **The seal refuses a tensor short of its length or a piece still held aside.**
    #[test]
    fn the_seal_refuses_what_is_missing() {
        let image = image();
        let mut ignore = |_: usize, _: u64, _: &[u8]| -> Result<(), ()> { Ok(()) };
        let mut placing = Placing::new(runs()).expect("runs");
        placing
            .write(0, &image[0..250], &mut ignore)
            .expect("in order");
        assert!(matches!(
            placing.finish(),
            Err(PlaceRefusal::Incomplete {
                tensor: 2,
                written: 50,
                length: 56
            })
        ));
        let mut placing = Placing::new(runs()).expect("runs");
        placing
            .write(0, &image[0..90], &mut ignore)
            .expect("in order");
        placing
            .write(92, &image[92..256], &mut ignore)
            .expect("ahead");
        assert!(placing.finish().is_err());
    }

    fn record(
        rows: u32,
        columns: u32,
        block: u32,
        shift: u32,
        encoding: u32,
        length: u64,
    ) -> ResidentMetadataSource {
        ResidentMetadataSource {
            name: "blk.0.ffn_down.weight".to_owned(),
            source_artifact_hash: tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::new("test", 1).expect("a schema"),
                [0; 32],
            ),
            source_byte_offset: 0,
            source_byte_length: 0,
            source_dimensions: Vec::new(),
            source_encoding: 0,
            source_content_hash: tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::new("test", 1).expect("a schema"),
                [0; 32],
            ),
            destination_span: 0,
            destination_offset: 4096,
            destination_length: length,
            destination_rows: rows,
            destination_columns: columns,
            destination_groups: 0,
            destination_encoding: encoding,
            destination_group_shift: shift,
            destination_row_padding: 0,
            destination_block_bytes: block,
            destination_alignment: 256,
        }
    }

    /// **A record's run is cut in its transform's units**: an interleaved record in 32-row groups and an FP8
    /// record's scale tail by `f32`; a row-major record in 32-row groups and one unit of its last rows; a constant by
    /// value; a length that is not whole rows refused.
    ///
    /// **Mutation.** Cut a record in 16-row tiles: its unit is half the group and the first case fails; an FP8 record
    /// not interleaved, read with its tail in its rows, is admitted.
    #[test]
    fn a_records_run_is_cut_in_its_transforms_units() {
        // 64 interleaved rows of two 136-byte steps: two groups of 32 rows of 272 bytes
        let run =
            run_of(3, &record(64, 512, 136, 5, MXFP4_RESIDENT, 64 * 272)).expect("interleaved");
        assert_eq!((run.source, run.start), (3, 4096));
        assert_eq!(
            run.regions,
            vec![UnitStretch {
                length: 64 * 272,
                unit: 32 * 272
            }]
        );
        // FP8: 32 rows of 256 one-byte codes, then 32 scales
        let run = run_of(
            0,
            &record(32, 256, 256, 5, FP8_CHANNEL_RESIDENT, 32 * 256 + 32 * 4),
        )
        .expect("fp8");
        assert_eq!(
            run.regions,
            vec![
                UnitStretch {
                    length: 32 * 256,
                    unit: 32 * 256
                },
                UnitStretch {
                    length: 128,
                    unit: 4
                }
            ]
        );
        // a row-major record of 40 rows of 210 bytes: one 32-row group, then 8 rows as one unit
        let run = run_of(0, &record(40, 256, 210, 0, 0, 40 * 210)).expect("row-major");
        assert_eq!(
            run.regions,
            vec![
                UnitStretch {
                    length: 32 * 210,
                    unit: 32 * 210
                },
                UnitStretch {
                    length: 8 * 210,
                    unit: 8 * 210
                }
            ]
        );
        // a constant of 10 values
        let run = run_of(0, &record(10, 1, 4, 0, 0, 40)).expect("constant");
        assert_eq!(
            run.regions,
            vec![UnitStretch {
                length: 40,
                unit: 4
            }]
        );
        assert!(
            run_of(0, &record(40, 256, 210, 0, 0, 40 * 210 + 1)).is_err(),
            "not whole rows"
        );
        assert!(
            run_of(
                0,
                &record(32, 256, 256, 0, FP8_CHANNEL_RESIDENT, 32 * 256 + 32 * 4)
            )
            .is_err(),
            "an FP8 record not interleaved"
        );
        assert!(
            run_of(0, &record(40, 256, 136, 5, MXFP4_RESIDENT, 40 * 136)).is_err(),
            "not whole groups"
        );
        // the weights span's records with bytes, in record order; a sidecar of no bytes and a constant left out
        let mut sidecar = record(0, 0, 0, 0, 0, 0);
        sidecar.destination_offset = 0;
        let mut constant = record(10, 1, 4, 0, 0, 40);
        constant.destination_span = 1;
        let runs = runs_of(
            &[sidecar, record(40, 256, 210, 0, 0, 40 * 210), constant],
            0,
        )
        .expect("runs");
        assert_eq!(
            runs.iter().map(|run| run.source).collect::<Vec<_>>(),
            vec![1]
        );
    }

    /// **Runs that are not whole units or that overlap are refused at the start.**
    #[test]
    fn runs_are_checked() {
        let bad = vec![TensorRun {
            source: 0,
            start: 0,
            regions: vec![UnitStretch {
                length: 10,
                unit: 4,
            }],
        }];
        assert!(Placing::new(bad).is_err());
        let overlap = vec![
            TensorRun {
                source: 0,
                start: 0,
                regions: vec![UnitStretch { length: 8, unit: 4 }],
            },
            TensorRun {
                source: 0,
                start: 4,
                regions: vec![UnitStretch { length: 8, unit: 4 }],
            },
        ];
        assert!(Placing::new(overlap).is_err());
    }
}
