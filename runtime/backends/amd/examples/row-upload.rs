// =============================================================================
// File: row-upload.rs
// Description: Proves the block table the card reads is the block table the host mapped, by claiming a region and reading that buffer back.
// Example: cargo run --release -p tenta-backend-amd --features amd --example row-upload
// =============================================================================
//
// A development example. It is not in the measured binary's dependency closure and no production
// path reaches it.
//
// **What it decides.** `NativePrefillEngine::row_for` maps a region, sends the row back to the card
// if the mapping moved it, and only then answers with an address. The *mapping* is checked by value
// in `tenta-cache` and the *address* cannot be computed without it — `BlockTable::map_and_row`
// answers with a `MappedRow` that has no other source. The **upload** had neither: it is two lines
// that need a card, so it was pinned by its text, and a critic deadened it with `if false &&` and
// ran all one hundred and ninety tests green.
//
// Re-running `span-graft` and `prefix-movement` with the upload deadened did not catch it either,
// which is measured in `evidence/TF-P02-054/raw/mutations-on-the-card-2026-09-08.txt` rather than
// assumed: both copy through `BlockTable::runs` on the host and never read the card's row.
//
// This does. Under a pooled table the row starts as `UNMAPPED` for every entry, so claiming a
// region is a change the card must be told about, and the two copies of the table either agree
// afterwards or they do not.
//
// **What it is not.** The block table is allocated in host-visible memory the card reads, so the
// readback is a host load through this process's own mapping rather than a round trip through the
// board. It reads the very bytes a dispatch consumes and proves the write ran, landed at the right
// offset and carried the right row; it cannot see a coherence or visibility failure. Saying it
// "reads the table off the card" would claim the second thing, and an earlier version of this file
// did.
//
// **And it grafts into a region that is not already mapped past the landing**, which is the case
// `span-graft` structurally cannot reach. That example fills its whole region with a background
// stamp before it grafts, so by the time the graft claims anything the region already holds every
// block it will ever touch — and a mutation that claimed the wrong range was invisible to it,
// again measured rather than assumed. Here the region is claimed to exactly the position the graft
// lands at, so the blocks the graft writes are blocks only the graft's own claim can map.

use std::io;
use tenta_backend_amd::kernels::chunk::{KV_ELEMENTS, NativePrefillEngine, ProgramShape, Seat};
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;

/// Bielik's shape, so the geometry is a real one. Few layers: this reads a table, not a model.
const LAYERS: usize = 4;
const HIDDEN: usize = 4096;
const QUERY_HEADS: usize = 32;
const FEED_FORWARD: usize = 14_336;
const RMS_EPSILON: f32 = 1.0e-5;

/// Positions the claim covers, and the seat it is made in. The second seat, for the reason
/// `prefix-movement` gives: the first seat's row begins at offset zero whatever the row width is.
const POSITIONS: usize = 512;
const SEATS: usize = 2;

/// How wide each region is cut. Wider than `POSITIONS + SPAN` on purpose: the point of the second
/// phase is a graft landing on blocks the region **can** hold and does not yet, so the region must
/// have room past what the first phase claimed.
const CACHE_POSITIONS: usize = 1024;

/// The span the second phase grafts, and where the rotary table it turns through comes from. The
/// span lands at `POSITIONS`, so every block it touches is one the graft's own claim has to map.
const SPAN: usize = 256;
const ROPE_BASE: f32 = 10_000.0;

/// How many entries of the table differ between the two copies, and the first one that does.
fn disagreement(here: &[u8], card: &[u8]) -> (usize, Option<usize>) {
    let differing = here
        .as_chunks::<4>()
        .0
        .iter()
        .zip(card.as_chunks::<4>().0.iter())
        .filter(|(left, right)| left != right)
        .count();
    let first = here
        .as_chunks::<4>()
        .0
        .iter()
        .zip(card.as_chunks::<4>().0.iter())
        .position(|(left, right)| left != right);
    (differing, first)
}

/// **How many blocks a table's rows actually hold: distinct physical blocks, not entries that are
/// not `UNMAPPED`.**
///
/// Those stopped being the same thing when the tail began repeating a region's highest mapped
/// block — the entry past the end that the flash attention loads has to land on a block the region
/// owns — so every entry of every row names a block the moment the row holds one, and counting the
/// sentinel says "sixty-five" for a region holding thirty-two. `BlockTable::map_through` carries
/// that correction in its own body; this example walked into it a second time and got a graft that
/// mapped nothing looking exactly like a graft that mapped sixteen blocks.
fn mapped_blocks(table: &[u8]) -> usize {
    let mut seen: Vec<[u8; 4]> = Vec::new();
    for entry in table.as_chunks::<4>().0 {
        let entry: [u8; 4] = *entry;
        if entry != u32::MAX.to_le_bytes() && !seen.contains(&entry) {
            seen.push(entry);
        }
    }
    seen.len()
}

/// One seat's row of the table: its entries, prefix first, then the tail that repeats the last one.
fn row_of(table: &[u8], seat: usize) -> Vec<u32> {
    let row_bytes = table.len() / SEATS;
    table[seat * row_bytes..(seat + 1) * row_bytes]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|entry| u32::from_le_bytes(*entry))
        .collect()
}

/// The distinct blocks one seat's row names — its prefix, since the tail only repeats the last.
fn row_blocks(table: &[u8], seat: usize) -> Vec<u32> {
    let mut seen = Vec::new();
    for entry in row_of(table, seat) {
        if entry != u32::MAX && !seen.contains(&entry) {
            seen.push(entry);
        }
    }
    seen
}

fn main() -> io::Result<()> {
    let context = NativeContext::open_primary()?;
    let shape = ProgramShape {
        query_heads: QUERY_HEADS,
        hidden: HIDDEN,
        kv_elements: KV_ELEMENTS,
    };
    let mut engine = NativePrefillEngine::with_cache(
        1 << 20,
        LAYERS,
        SEATS,
        CACHE_POSITIONS,
        RMS_EPSILON,
        FEED_FORWARD,
        shape,
    )?;
    engine.set_sequence(Seat::admitted(SEATS - 1))?;

    // Before anything claims: the two copies agree because the constructor wrote the table it
    // built, and a pooled table maps nothing. If this line ever says they differ, the constructor
    // and the map have come apart and nothing below means anything.
    let (here, card) = engine.block_table_and_the_buffer_the_card_reads()?;
    let (differing, first) = disagreement(&here, &card);
    println!(
        "row-upload before entries={} differing={differing} first={first:?}",
        here.len() / 4
    );
    if differing != 0 {
        return Err(io::Error::other(
            "the buffer the card reads did not start as the table the engine built",
        ));
    }

    // A restore writes the positions it moves, so it claims them, so it maps blocks the region did
    // not hold — which is a row the card has to be given.
    let bytes = engine.prefix_bytes(POSITIONS)?.to_allocate() as usize;
    let mut staging = MemoryBuffer::allocate(&context, bytes as u64, MemoryKind::HostData)?;
    staging.write(0, &vec![0u8; bytes])?;
    let _moved = engine.restore_prefix(POSITIONS, &staging)?;

    let (here, card) = engine.block_table_and_the_buffer_the_card_reads()?;
    let (differing, first) = disagreement(&here, &card);
    let mapped = mapped_blocks(&here);
    println!("row-upload after claimed_positions={POSITIONS} mapped_blocks={mapped}");
    println!("row-upload after differing={differing} first={first:?}");
    if mapped == 0 {
        return Err(io::Error::other(
            "the claim mapped nothing, so this run says nothing about the upload",
        ));
    }
    if differing != 0 {
        return Err(io::Error::other(format!(
            "the buffer the card reads holds a block table the host did not map: {differing} \
             entries differ, the first at entry {first:?}. A dispatch against this row addresses \
             blocks the region does not hold"
        )));
    }
    println!("row-upload sent=exact");

    // **Second phase: a graft that has to map the blocks it lands on.**
    //
    // The region holds `POSITIONS` and the span lands at `POSITIONS`, so the entries it writes into
    // are unmapped until its own claim maps them. A claim taken over the wrong range — the span's
    // length rather than the end of where it lands — leaves them unmapped, and the count below does
    // not move.
    engine.build_rotary_table(ROPE_BASE)?;
    let mapped_before = mapped_blocks(&here);
    let span_bytes = engine.prefix_bytes(SPAN)?.to_allocate() as usize;
    let _placed = engine.graft_span(POSITIONS, POSITIONS, SPAN, &vec![0u8; span_bytes])?;

    let (here, card) = engine.block_table_and_the_buffer_the_card_reads()?;
    let (differing, first) = disagreement(&here, &card);
    let mapped_after = mapped_blocks(&here);
    // How wide a block is, **measured from the run rather than declared here**: the first phase
    // claimed `POSITIONS` and the table came back holding `mapped_before` blocks, so that is what
    // one block covers. A second copy of the number in this file would be a second place the shape
    // lives, which is the defect the whole card is about.
    let block_positions = POSITIONS / mapped_before.max(1);
    let wanted = (POSITIONS + SPAN).div_ceil(block_positions);
    println!(
        "row-upload grafted at={POSITIONS} span={SPAN} mapped_blocks={mapped_before}->\
         {mapped_after} wanted={wanted}"
    );
    println!("row-upload grafted differing={differing} first={first:?}");
    if mapped_after < wanted {
        return Err(io::Error::other(format!(
            "the graft claimed too little: the region holds {mapped_after} blocks and the span it \
             landed on ends at block {wanted}. It wrote into entries nothing mapped"
        )));
    }
    if differing != 0 {
        return Err(io::Error::other(format!(
            "the buffer the card reads holds a block table the host did not map after the graft: \
             {differing} entries differ, the first at entry {first:?}"
        )));
    }
    println!("row-upload grafted=exact");

    // **Third phase: giving blocks back.** The seat holds the claim and the graft, forty-eight
    // blocks; keeping `POSITIONS` keeps thirty-two and gives sixteen back. The map changes, the row
    // changes, and the card has to be told — through the same `send_row` every other row change
    // takes. A truncation that changed the map and not the card leaves the card reading entries that
    // name blocks the free list will hand to another seat, which is the one read this pool must not
    // allow; so the two tables are compared again, and the count has to go down by what came back.
    let mapped_before = mapped_after;
    // What the seat is about to give back, read off its row before it does: the prefix entries
    // above the block `POSITIONS` ends in. Phase four follows these blocks into another seat.
    let kept = POSITIONS.div_ceil(block_positions);
    // Sliced by this seat's own count, not the table-wide one: the two agree here only because
    // seat 0 holds nothing yet, which a critic pointed out was an accident this relied on.
    let seat_one_held = row_blocks(&here, SEATS - 1).len();
    let given_back: Vec<u32> = row_of(&here, SEATS - 1)[kept..seat_one_held].to_vec();
    let returned = engine.truncate_sequence(Seat::admitted(SEATS - 1), POSITIONS)?;
    let (here, card) = engine.block_table_and_the_buffer_the_card_reads()?;
    let (differing, first) = disagreement(&here, &card);
    let mapped_kept = mapped_blocks(&here);
    println!(
        "row-upload truncated kept_positions={POSITIONS} returned={returned} \
         mapped_blocks={mapped_before}->{mapped_kept}"
    );
    println!("row-upload truncated differing={differing} first={first:?}");
    // Exactly the blocks `POSITIONS` needs are kept. A truncation to nothing — which the engine
    // could do and still pass the sum below, since `mapped_blocks` counts distinct entries — keeps
    // zero and gives back more than it was asked to.
    if mapped_kept != kept || returned != given_back.len() {
        return Err(io::Error::other(format!(
            "the seat kept {mapped_kept} blocks and gave back {returned}; keeping {POSITIONS} \
             positions keeps {kept} and gives back {}",
            given_back.len()
        )));
    }
    if returned == 0 || mapped_kept + returned != mapped_before {
        return Err(io::Error::other(format!(
            "the truncation gave back {returned} blocks and the table went from {mapped_before} to \
             {mapped_kept}; those have to add up"
        )));
    }
    if differing != 0 {
        return Err(io::Error::other(format!(
            "the buffer the card reads holds a block table the host did not map after the \
             truncation: {differing} entries differ, the first at entry {first:?}"
        )));
    }
    println!("row-upload truncated=exact");

    // **Fourth phase: the blocks one seat gave back arrive in another seat, and the card is told.**
    //
    // Served traffic has not shown this: the one `blocks_returned` a probe has recorded came from a
    // seat that took its own blocks straight back. Here seat 0 claims `POSITIONS` after seat 1 gave
    // sixteen back, so the free list hands seat 0 those sixteen first. Three things are checked:
    // seat 0 now holds every block seat 1 gave back; no physical block is in both seats' prefixes;
    // and the buffer the card reads is the table the host holds.
    engine.set_sequence(Seat::admitted(0))?;
    let _moved = engine.restore_prefix(POSITIONS, &staging)?;
    let (here, card) = engine.block_table_and_the_buffer_the_card_reads()?;
    let (differing, first) = disagreement(&here, &card);
    // Measured off the rows: the distinct blocks each names. `seat0_holds` was `kept` by
    // construction — a slice of that length — and a critic noticed it could not come out any other
    // way.
    let seat_zero = row_blocks(&here, 0);
    let seat_one = row_blocks(&here, SEATS - 1);
    let arrived = given_back
        .iter()
        .filter(|block| seat_zero.contains(block))
        .count();
    let shared = seat_zero
        .iter()
        .filter(|block| seat_one.contains(block))
        .count();
    println!(
        "row-upload moved given_back={} seat0_holds={} arrived_in_seat0={arrived} \
         held_by_both={shared}",
        given_back.len(),
        seat_zero.len()
    );
    println!("row-upload moved differing={differing} first={first:?}");
    if seat_zero.len() != kept || seat_one.len() != kept {
        return Err(io::Error::other(format!(
            "seat 0 holds {} blocks and seat 1 {}; each claimed {kept}",
            seat_zero.len(),
            seat_one.len()
        )));
    }
    if arrived != given_back.len() {
        return Err(io::Error::other(format!(
            "seat 1 gave back {} blocks and seat 0 received {arrived} of them",
            given_back.len()
        )));
    }
    if shared != 0 {
        return Err(io::Error::other(format!(
            "{shared} physical blocks are in both seats' prefixes"
        )));
    }
    if differing != 0 {
        return Err(io::Error::other(format!(
            "the buffer the card reads holds a block table the host did not map after a block \
             moved between seats: {differing} entries differ, the first at entry {first:?}"
        )));
    }
    println!("row-upload moved=exact");
    Ok(())
}
