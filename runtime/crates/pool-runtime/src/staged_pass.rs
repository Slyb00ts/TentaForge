// =============================================================================
// File: staged_pass.rs
// Description: The one plan of a prompt pass whose seat holds key/value blocks in a host store read in place: the seat's
//              stored history cut into parts of whole splits, each part's stored slots merged into runs copied into one of
//              the device's staging windows, and the table its attention reads the staged blocks through.
// Example: let plan = staged_pass(&entries, written_from, shape)?; for part in &plan.parts { copy(part); attend(part.splits.clone()); }
// =============================================================================

//! **A host store read in place is read once a pass, not once a tile and a head** (ADR-0069 amendment of 2026-12-08,
//! the staged pass). A device whose attention reads a store slot where it lies (NVIDIA's Gemma 4 pool past the card)
//! reads every stored byte once for each key tile of the pass's rows and each query head of a key head: a 120K prompt
//! on one 3090 moved about 45 TB over the link for 1.4 TB of history. A staged pass copies each stored block of the seat's
//! history into the device's own memory once a layer (once a head group, where the device launches its heads in
//! groups), and the attention reads it there.
//!
//! **Parts.** The history is cut into parts of whole splits of the pass's rows (the device's split rule, the positions one
//! split holds), so a part's launch computes exactly the records the one launch over every split computes, and the one
//! combine after the last part reads them in the one ascending order: no bit moves. A part holds at most a window's
//! slots of stored blocks; a split's card blocks are read where they are.
//!
//! **Windows and their order.** Part `p` is staged into window `p % windows` ([`StagedPassShape::windows`], the device's
//! figure, at least two), so the parts after `p` are copied while part `p` is attended, as many ahead as the windows
//! hold. A device keeps one *staged* and one *released* signal a window: its copy queue
//! waits for the window's last release (by part `p - windows` of the same layer, or by the last part that held it in the
//! layer before) before it writes the window, then signals it staged; its compute waits for that signal, attends the
//! part, and signals the window released. The window of a part is the same in every layer and head group, so one table
//! serves the whole pass ([`StagedPassPlan::table`]).
//!
//! **The table.** Every stored block of the history is named in [`StagedPassPlan::table`] by its staging slot,
//! `stage_from + window * window_slots + k`; card blocks keep their ids. A block the pass writes (at or past
//! `written_from`) is never staged: a pass whose written blocks lie in the store is refused here
//! ([`StagedPassRefusal::WrittenInTheStore`]) and read in place, as before.
//!
//! **What the device supplies**: its split rule's figure, its windows' slots, the id its staged reads start at, its copy
//! queue and signals. AMD's staged road and the Apple GPU's one-memory tier read the same plan.

use crate::stream_plan::StagedRun;
use std::ops::Range;

/// **The figures a staged pass is planned against.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedPassShape {
    /// The first id of a store slot: an entry at or past it names slot `entry - store_from`.
    pub store_from: u32,
    /// The id the staged launches read their staging slots from: slot `s` is entry `stage_from + s`.
    pub stage_from: u32,
    /// The blocks one split of the pass's rows holds (the device's split rule over the rows' longest).
    pub split_blocks: u32,
    /// The splits the pass's rows are cut into (the last may be short).
    pub splits: u32,
    /// The slots of one window, in blocks.
    pub window_slots: u32,
    /// The windows the parts take in turn: part `p` in window `p % windows`, so a copy runs up to `windows - 1` parts
    /// ahead of the attention.
    pub windows: usize,
}

/// **One part of a staged pass**: the splits it attends, the window it is staged into and the runs copied there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedPart {
    pub splits: Range<u32>,
    pub window: usize,
    /// Runs of consecutive store slots (`store_first`) into consecutive staging slots (`slot_first`, counted from the
    /// first window's first slot).
    pub copies: Vec<StagedRun>,
}

/// **A staged pass's plan**: its parts in their order and the table its staged launches read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedPassPlan {
    pub parts: Vec<StagedPart>,
    pub table: Vec<u32>,
    /// The blocks the plan copies (every part's runs), once a layer.
    pub staged_blocks: u32,
}

/// Why a pass is not staged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StagedPassRefusal {
    /// A block the pass writes lies in the store: its attention reads it in place.
    WrittenInTheStore { block: usize },
    /// One split holds more stored blocks than a window's slots.
    SplitPastTheWindow { split: u32, blocks: u32, slots: u32 },
    /// A split of no block, a window of no slot, or no window.
    NoSplit,
}

impl std::fmt::Display for StagedPassRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WrittenInTheStore { block } => write!(
                formatter,
                "written-in-the-store: block {block}, which the pass writes, lies in the host store"
            ),
            Self::SplitPastTheWindow {
                split,
                blocks,
                slots,
            } => write!(
                formatter,
                "split-past-the-window: split {split} holds {blocks} stored blocks past a window of {slots} slots"
            ),
            Self::NoSplit => write!(
                formatter,
                "no-split: a split or a window of no block, or no window"
            ),
        }
    }
}

/// **Plans a staged pass over a seat's `entries`** (its block ids in position order, entry `j` holding positions
/// `16 j ..`), whose pass writes the blocks from `written_from` on. `None` where no block of the history lies in the store
/// (the pass reads nothing in place).
///
/// # Errors
/// A written block in the store, a split whose stored blocks pass a window, or a shape of no split or no slot.
pub fn staged_pass(
    entries: &[u32],
    written_from: usize,
    shape: StagedPassShape,
) -> Result<Option<StagedPassPlan>, StagedPassRefusal> {
    let StagedPassShape {
        store_from,
        stage_from,
        split_blocks,
        splits,
        window_slots,
        windows,
    } = shape;
    if split_blocks == 0 || window_slots == 0 || windows == 0 {
        return Err(StagedPassRefusal::NoSplit);
    }
    let stored = |id: u32| id >= store_from;
    if let Some(block) = entries
        .iter()
        .enumerate()
        .skip(written_from)
        .find_map(|(block, id)| stored(*id).then_some(block))
    {
        return Err(StagedPassRefusal::WrittenInTheStore { block });
    }
    let history = entries.get(..written_from).unwrap_or(entries);
    if !history.iter().any(|id| stored(*id)) {
        return Ok(None);
    }
    // the stored blocks of each split
    let split_of = |block: usize| (block / split_blocks as usize) as u32;
    let mut in_split = vec![0_u32; splits as usize];
    for (block, id) in history.iter().enumerate() {
        if stored(*id) {
            let split = split_of(block);
            let Some(count) = in_split.get_mut(split as usize) else {
                return Err(StagedPassRefusal::NoSplit);
            };
            *count += 1;
        }
    }
    if let Some((split, blocks)) = in_split
        .iter()
        .enumerate()
        .find(|(_, blocks)| **blocks > window_slots)
    {
        return Err(StagedPassRefusal::SplitPastTheWindow {
            split: split as u32,
            blocks: *blocks,
            slots: window_slots,
        });
    }
    // parts: whole splits, as many as a window holds; the last part ends at the rows' last split
    let mut bounds: Vec<(Range<u32>, u32)> = Vec::new();
    let mut first = 0_u32;
    let mut held = 0_u32;
    for (split, blocks) in in_split.iter().enumerate() {
        let split = split as u32;
        if held + blocks > window_slots {
            bounds.push((first..split, held));
            (first, held) = (split, 0);
        }
        held += blocks;
    }
    bounds.push((first..splits, held));
    let mut table = entries.to_vec();
    let mut parts = Vec::with_capacity(bounds.len());
    let mut staged_blocks = 0;
    for (at, (range, _)) in bounds.into_iter().enumerate() {
        let window = at % windows;
        let mut slot = window as u32 * window_slots;
        let mut copies: Vec<StagedRun> = Vec::new();
        let blocks = (range.start * split_blocks) as usize
            ..((range.end * split_blocks) as usize).min(history.len());
        for (block, &id) in history
            .iter()
            .enumerate()
            .take(blocks.end)
            .skip(blocks.start)
        {
            if !stored(id) {
                continue;
            }
            let store_slot = id - store_from;
            match copies.last_mut() {
                Some(run)
                    if run.store_first + run.count == store_slot
                        && run.slot_first + run.count == slot =>
                {
                    run.count += 1;
                }
                _ => copies.push(StagedRun {
                    store_first: store_slot,
                    slot_first: slot,
                    count: 1,
                }),
            }
            if let Some(entry) = table.get_mut(block) {
                *entry = stage_from + slot;
            }
            slot += 1;
            staged_blocks += 1;
        }
        parts.push(StagedPart {
            splits: range,
            window,
            copies,
        });
    }
    Ok(Some(StagedPassPlan {
        parts,
        table,
        staged_blocks,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const STORE: u32 = 100;
    const STAGE: u32 = 100;

    fn shape(split_blocks: u32, splits: u32, window_slots: u32) -> StagedPassShape {
        StagedPassShape {
            store_from: STORE,
            stage_from: STAGE,
            split_blocks,
            splits,
            window_slots,
            windows: 2,
        }
    }

    /// **A history cut into parts of whole splits, its stored runs merged, the windows alternating**: twelve blocks in
    /// splits of four (three splits), blocks 0 and 1 on the card, 2 to 9 in store slots 7, 8, 9, 3, 4, 5, 6, 20, the
    /// pass writing blocks 10 and 11 on the card; a window of four slots. Split 0 holds two stored blocks, split 1 four,
    /// split 2 two: three parts, windows 0, 1, 0; and windows 0, 1, 2 where the device keeps three.
    ///
    /// **Mutation caught:** a part cut inside a split, runs not merged over consecutive slots (or merged across a gap of
    /// the store), a window that does not alternate (or turns at two windows of three), a card block or a written block named by a staging slot.
    #[test]
    fn a_history_is_cut_into_parts_of_whole_splits_its_runs_merged() {
        let entries = [0, 1, 107, 108, 109, 103, 104, 105, 106, 120, 2, 3];
        let plan = staged_pass(&entries, 10, shape(4, 3, 4))
            .expect("planned")
            .expect("a stored history");
        assert_eq!(
            plan.parts,
            vec![
                StagedPart {
                    splits: 0..1,
                    window: 0,
                    copies: vec![StagedRun {
                        store_first: 7,
                        slot_first: 0,
                        count: 2
                    }],
                },
                StagedPart {
                    splits: 1..2,
                    window: 1,
                    copies: vec![
                        StagedRun {
                            store_first: 9,
                            slot_first: 4,
                            count: 1
                        },
                        StagedRun {
                            store_first: 3,
                            slot_first: 5,
                            count: 3
                        },
                    ],
                },
                StagedPart {
                    splits: 2..3,
                    window: 0,
                    copies: vec![
                        StagedRun {
                            store_first: 6,
                            slot_first: 0,
                            count: 1
                        },
                        StagedRun {
                            store_first: 20,
                            slot_first: 1,
                            count: 1
                        },
                    ],
                },
            ]
        );
        assert_eq!(
            plan.table,
            vec![0, 1, 100, 101, 104, 105, 106, 107, 100, 101, 2, 3]
        );
        assert_eq!(plan.staged_blocks, 8);
        // three windows: the third part takes the third window, its slots past the first two windows'
        let three = staged_pass(
            &entries,
            10,
            StagedPassShape {
                windows: 3,
                ..shape(4, 3, 4)
            },
        )
        .expect("planned")
        .expect("a stored history");
        assert_eq!(
            three
                .parts
                .iter()
                .map(|part| part.window)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            three.table,
            vec![0, 1, 100, 101, 104, 105, 106, 107, 108, 109, 2, 3]
        );
    }

    /// **Splits that fit a window together are one part**: a window of seven slots holds splits 0 and 1 (six stored
    /// blocks), split 2 its own part in the other window.
    ///
    /// **Mutation caught:** a part a split, or a part past its window.
    #[test]
    fn splits_that_fit_a_window_together_are_one_part() {
        let entries = [0, 1, 107, 108, 109, 103, 104, 105, 106, 120, 2, 3];
        let plan = staged_pass(&entries, 10, shape(4, 3, 7))
            .expect("planned")
            .expect("a stored history");
        let ranges: Vec<_> = plan
            .parts
            .iter()
            .map(|part| (part.splits.clone(), part.window))
            .collect();
        assert_eq!(ranges, vec![(0..2, 0), (2..3, 1)]);
        assert_eq!(plan.table[2..10], [100, 101, 102, 103, 104, 105, 107, 108]);
    }

    /// **A pass that writes into the store, a split past the window and a history on the card**: refused by name, and
    /// nothing to stage.
    ///
    /// **Mutation caught:** a written store block staged (its bytes copied before the pass writes them), a split cut
    /// across two parts, a plan for a history with nothing stored.
    #[test]
    fn a_written_store_block_and_a_split_past_the_window_are_refused() {
        let entries = [0, 107, 108, 109, 110, 111];
        assert_eq!(
            staged_pass(&entries, 4, shape(4, 2, 8)),
            Err(StagedPassRefusal::WrittenInTheStore { block: 4 })
        );
        assert_eq!(
            staged_pass(&entries[..4], 4, shape(4, 1, 2)),
            Err(StagedPassRefusal::SplitPastTheWindow {
                split: 0,
                blocks: 3,
                slots: 2
            })
        );
        assert_eq!(staged_pass(&[0, 1, 2, 3], 2, shape(4, 1, 2)), Ok(None));
        assert_eq!(
            staged_pass(&entries, 4, shape(0, 2, 8)),
            Err(StagedPassRefusal::NoSplit)
        );
    }
}
