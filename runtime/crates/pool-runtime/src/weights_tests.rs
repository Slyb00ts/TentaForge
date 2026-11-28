// =============================================================================
// File: weights_tests.rs
// Description: The shared weight-streaming mechanism held without a device: the window, the plan's units and refusals, the arena's routing of every offset to its part, and the driver staging units into host slots through the slot ledger with every leaf checked where it lies.
// Example: cargo test -p tenta-pool-runtime weights
// =============================================================================

use super::*;
use std::io;
use tenta_execution_artifact::{ChunkDigest, chunk_leaves_parallel};

/// One leaf of the tree, the unit of the tests' layers.
const LEAF: usize = 1 << 20;
/// The tests' page.
const PAGE: u64 = 16_384;
/// The tests' layers.
const LAYERS: usize = 6;

fn leaves_of(bytes: &[u8]) -> Vec<ChunkDigest> {
    chunk_leaves_parallel(bytes, 2)
}

/// A layer's bytes: one tensor of `LEAF - 10 * layer` bytes of a pattern, in a unit of one leaf.
fn layer_bytes(layer: usize) -> Vec<u8> {
    (0..LEAF - 10 * layer)
        .map(|at| ((at * 7 + layer * 13) % 251) as u8)
        .collect()
}

/// Six one-leaf layers then a tail of 3,000 bytes: the unit starts, the layers' tensors and bytes.
fn layered() -> (Vec<u64>, Vec<StagedTensor>, Vec<Vec<u8>>, u64) {
    let leaf = LEAF as u64;
    let mut starts: Vec<u64> = (0..=LAYERS).map(|layer| layer as u64 * leaf).collect();
    let tail = 3000_u64;
    let bytes: Vec<Vec<u8>> = (0..LAYERS).map(layer_bytes).collect();
    let tensors = bytes
        .iter()
        .enumerate()
        .map(|(layer, bytes)| StagedTensor {
            name: format!("blk.{layer}.ffn_down.weight"),
            offset: layer as u64 * leaf,
            length: bytes.len() as u64,
            leaves: leaves_of(bytes),
        })
        .collect();
    // the last start is the tail's
    starts.truncate(LAYERS + 1);
    (starts, tensors, bytes, LAYERS as u64 * leaf + tail)
}

/// The ask under which the top `streamed` layers stream (the window and the tail held, the rest
/// resident, a disk large enough).
fn ask_streaming(streamed: usize, arena: u64, starts: &[u64]) -> PlanAsk {
    let window = window(starts, 3000, PAGE).expect("a window");
    let leaf = LEAF as u64;
    PlanAsk {
        weights_span: (0, arena),
        weights_end: arena,
        arena_bytes: arena,
        host_bytes: window.window_bytes + 3000,
        disk_bytes: 1 << 30,
        on_device: (LAYERS - streamed) as u64 * leaf,
        page: PAGE,
    }
}

/// Host buffers as the device's.
struct Host(Vec<u8>);
impl ArenaBuffer for Host {
    fn length(&self) -> u64 {
        self.0.len() as u64
    }
    fn read(&self, at: usize, length: usize) -> Option<&[u8]> {
        self.0.get(at..at.checked_add(length)?)
    }
    fn write(&mut self, at: usize, bytes: &[u8]) -> io::Result<()> {
        self.0
            .get_mut(at..at + bytes.len())
            .ok_or_else(|| io::Error::other("past the buffer"))?
            .copy_from_slice(bytes);
        Ok(())
    }
}
struct Slots(Vec<Vec<u8>>);
impl StagingSlots for Slots {
    fn slot_host(&mut self, slot: usize) -> Option<&mut [u8]> {
        self.0.get_mut(slot).map(Vec::as_mut_slice)
    }
}

/// **The window is the slots of the widest unit, paged, and the units.** Mutation: charge a read
/// buffer beside the slots, or take the first unit as the widest: this fails.
#[test]
fn the_window_is_the_slots_of_the_widest_unit() {
    let starts = [0_u64, 100, 100 + 70_000, 100 + 70_000 + 30];
    let window = window(&starts, 512, PAGE).expect("a window");
    assert_eq!(window.unit_bytes, 70_000);
    assert_eq!(
        window.window_bytes,
        2 * 81_920,
        "two slots of 70,000 in 16 KiB pages"
    );
    assert_eq!(
        (window.slots, window.units, window.resident_bytes),
        (2, 3, 512)
    );
    assert!(super::window(&[0], 0, PAGE).is_err(), "no layer, no window");
}

/// **The plan streams the top layers, each a unit with its tensors and its paged place in the
/// file, and routes every offset to its part.** Mutation: place the units unpaged, put a tensor in
/// the wrong unit, or route a streamed byte to the resident part: this fails.
#[test]
fn the_plan_streams_the_top_layers_and_routes_every_offset() {
    let (starts, tensors, _, arena) = layered();
    let plan =
        WeightPlan::decide(&starts, &tensors, ask_streaming(3, arena, &starts)).expect("a plan");
    assert!(plan.streams());
    assert_eq!(plan.first_layer, 3);
    assert_eq!(plan.units.len(), 3);
    let leaf = LEAF as u64;
    assert_eq!(plan.resident_end(), 3 * leaf);
    assert_eq!(plan.tail_start(), 6 * leaf);
    assert_eq!(plan.streamed_bytes(), 3 * leaf);
    for (index, unit) in plan.units.iter().enumerate() {
        assert_eq!(unit.start, (3 + index) as u64 * leaf);
        assert_eq!(unit.file_offset, index as u64 * leaf, "paged by SPILL_PAGE");
        assert_eq!(unit.tensors.len(), 1);
        assert_eq!(
            unit.tensors[0].name,
            format!("blk.{}.ffn_down.weight", 3 + index)
        );
    }
    assert_eq!(plan.spill_bytes(), 3 * leaf);
    assert_eq!(plan.locate(10, 100), Some(Place::Resident(10)));
    assert_eq!(plan.locate(6 * leaf + 5, 10), Some(Place::Tail(5)));
    assert_eq!(
        plan.locate(4 * leaf + 7, 10),
        Some(Place::Spilled {
            unit: 1,
            file_offset: leaf + 7
        })
    );
    assert_eq!(plan.locate(3 * leaf - 5, 10), None, "across the run's edge");
    assert_eq!(plan.locate(4 * leaf - 5, 10), None, "across a unit's edge");
    assert_eq!(plan.locate(arena - 5, 10), None, "past the arena");
    assert_eq!(
        (plan.unit_of(2), plan.unit_of(3), plan.unit_of(6)),
        (None, Some(0), None)
    );
    assert_eq!(
        plan.offset_in_unit(1, 4 * leaf + 64, 100).expect("inside"),
        64
    );
    assert!(
        plan.offset_in_unit(1, 4 * leaf + leaf - 50, 100).is_err(),
        "past the unit"
    );
    assert!(
        plan.offset_in_unit(1, 3 * leaf, 10).is_err(),
        "before the unit"
    );
}

/// **A plan refuses what it cannot stream**: weights past the span, a tensor across a unit's edge.
/// A plan whose device holds everything streams nothing.
#[test]
fn the_plan_refuses_what_it_cannot_stream() {
    let (starts, mut tensors, _, arena) = layered();
    let mut ask = ask_streaming(3, arena, &starts);
    ask.weights_end = arena + 1;
    assert!(WeightPlan::decide(&starts, &tensors, ask).is_err());
    tensors[4].length = LEAF as u64 + 1;
    let error = WeightPlan::decide(&starts, &tensors, ask_streaming(3, arena, &starts))
        .expect_err("a tensor across a unit");
    assert!(error.to_string().contains("crosses the edge"), "{error}");
    let (starts, tensors, _, arena) = layered();
    let mut whole = ask_streaming(0, arena, &starts);
    whole.on_device = arena;
    let plan = WeightPlan::decide(&starts, &tensors, whole).expect("a plan");
    assert!(!plan.streams());
    assert!(plan.units.is_empty());
}

/// **The arena routes writes and reads**: the resident part and the tail are buffers, a streamed
/// write lands in the spill file at its unit's place, a streamed read is no byte of memory, and a
/// write across two parts is refused.
#[test]
fn the_arena_routes_writes_to_their_part() {
    let (starts, tensors, bytes, arena) = layered();
    let plan =
        WeightPlan::decide(&starts, &tensors, ask_streaming(3, arena, &starts)).expect("a plan");
    let leaf = LEAF as u64;
    let spill = SpillFile::create(&std::env::temp_dir(), plan.spill_bytes()).expect("a file");
    let mut weights = StreamArena::streamed(
        Host(vec![0; plan.resident_end() as usize]),
        Host(vec![0; (arena - plan.tail_start()) as usize]),
        spill,
        plan.clone(),
    );
    for (layer, layer_bytes) in bytes.iter().enumerate() {
        weights
            .write(layer as u64 * leaf, layer_bytes)
            .expect("a layer written");
    }
    weights.write(6 * leaf, &[7; 3000]).expect("the tail");
    assert_eq!(weights.bytes(0, 16), Some(&bytes[0][..16]));
    assert_eq!(weights.bytes(6 * leaf, 4), Some(&[7_u8; 4][..]));
    assert_eq!(
        weights.bytes(3 * leaf, 4),
        None,
        "a streamed byte is no byte of memory"
    );
    assert!(
        weights.write(3 * leaf - 2, &[1; 4]).is_err(),
        "across two parts"
    );
    assert_eq!(weights.weights_on_disk(), 3 * leaf);
    assert_eq!(weights.arena_bytes(), arena);
}

/// **The driver stages a pass's units through the ledger, checking every leaf in place**:
/// the first two units staged before the work opens, a cut asked at the third, the third staged
/// into the first slot only after the cut, every slot's bytes the layer's; a flipped leaf zeroes
/// its slot and poisons the stream, so the next pass is refused with the same fault.
///
/// Mutation: stage past a slot the open work names, skip the leaf check, or forget the fault: this
/// fails.
#[test]
fn the_driver_stages_through_the_ledger_and_poisons_on_a_bad_leaf() {
    let (starts, tensors, bytes, arena) = layered();
    let plan =
        WeightPlan::decide(&starts, &tensors, ask_streaming(3, arena, &starts)).expect("a plan");
    let leaf = LEAF as u64;
    let spill_bytes = plan.spill_bytes();
    let mut weights = StreamArena::streamed(
        Host(vec![0; plan.resident_end() as usize]),
        Host(vec![0; (arena - plan.tail_start()) as usize]),
        SpillFile::create(&std::env::temp_dir(), spill_bytes).expect("a file"),
        plan.clone(),
    );
    for (layer, layer_bytes) in bytes.iter().enumerate() {
        weights
            .write(layer as u64 * leaf, layer_bytes)
            .expect("written");
    }
    let mut slots = Slots(vec![vec![0x5A; plan.slot_bytes as usize]; 2]);
    let mut stream = WeightStream::default();
    stream.admit().expect("healthy");
    stream.begin_pass().expect("a pass");
    let spill = &weights.stream().expect("streamed").spill;
    stream
        .stage_from(0, &plan, spill, &mut slots)
        .expect("staged");
    assert_eq!(stream.step(2, &plan), StreamStep::Arena);
    assert_eq!(stream.step(3, &plan), StreamStep::Slot { slot: 0, unit: 0 });
    assert_eq!(stream.step(4, &plan), StreamStep::Slot { slot: 1, unit: 1 });
    assert_eq!(
        stream.step(5, &plan),
        StreamStep::CutFirst,
        "unit 2's slot is the open work's"
    );
    let length = bytes[3].len();
    assert_eq!(
        &slots.0[0][..length],
        &bytes[3][..],
        "unit 0 staged, leaf-checked"
    );
    assert!(
        slots.0[0][length..LEAF].iter().all(|byte| *byte == 0),
        "its gap zeroed"
    );
    stream.cut();
    stream
        .stage_from(2, &plan, spill, &mut slots)
        .expect("staged");
    assert_eq!(stream.step(5, &plan), StreamStep::Slot { slot: 0, unit: 2 });
    assert_eq!(&slots.0[0][..bytes[5].len()], &bytes[5][..]);
    stream.completed();

    // a unit its slot still holds from completed work is named again and not read: slot 1 holds
    // unit 1, so staging from unit 1 leaves its bytes as they are even when the file changes
    let mut changed = bytes[4].clone();
    changed[0] ^= 1;
    let unit1 = plan.units[1].clone();
    weights
        .stream_mut()
        .expect("streamed")
        .spill
        .write_at(unit1.file_offset, &changed)
        .expect("changed");
    let spill = &weights.stream().expect("streamed").spill;
    stream.begin_pass().expect("a pass");
    stream
        .stage_from(1, &plan, spill, &mut slots)
        .expect("staged");
    assert_eq!(stream.step(4, &plan), StreamStep::Slot { slot: 1, unit: 1 });
    assert_eq!(
        &slots.0[1][..bytes[4].len()],
        &bytes[4][..],
        "named again, not read"
    );
    stream.completed();
    weights
        .stream_mut()
        .expect("streamed")
        .spill
        .write_at(unit1.file_offset, &bytes[4])
        .expect("restored");

    // a flipped byte of unit 0 in the file: refused when staged, its slot zeroed, the stream poisoned
    let unit = plan.units[0].clone();
    let mut flipped = bytes[3].clone();
    flipped[100] ^= 1;
    weights
        .stream_mut()
        .expect("streamed")
        .spill
        .write_at(unit.file_offset, &flipped)
        .expect("corrupted");
    let spill = &weights.stream().expect("streamed").spill;
    stream.begin_pass().expect("a pass");
    let error = stream
        .stage_from(0, &plan, spill, &mut slots)
        .expect_err("a bad leaf");
    assert!(
        error.to_string().contains("blk.3.ffn_down.weight"),
        "{error}"
    );
    assert!(
        slots.0[0].iter().all(|byte| *byte == 0),
        "a refused slot holds nothing"
    );
    assert!(stream.admit().is_err(), "poisoned");
    assert!(
        stream.begin_pass().is_err(),
        "every later pass answers the fault"
    );
}
