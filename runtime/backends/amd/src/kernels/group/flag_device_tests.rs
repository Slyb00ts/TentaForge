// =============================================================================
// File: flag_device_tests.rs
// Description: Card checks of a tensor group's in-kernel handoff (`tenta_tensor_parallel::flags`) on a pair of
//              cards: the frame's all-reduces over the flags sum as the host does, exchange after exchange and
//              step after step, and the gated road's alike (each road's time an exchange printed, a diagnostic);
//              a wait whose peer never raises ends within its budget with the record that fences the group by
//              name and raises nothing after it; a peer whose host broke up ends the wait on its record.
// Example: cargo test --release -p tenta-backend-amd flag_device_tests -- --ignored --test-threads=1
// =============================================================================

use super::frame::{FrameParts, GroupFrame};
use super::{
    ExchangeMap, FLAGS_RAISE, FLAGS_WAIT, FlagBlock, GroupCards, ReceiveSlots, SIGNAL_STRIDE,
    TensorMeeting, TensorPeer, TensorRank, signal_bank,
};
use crate::discovery::Device;
use crate::kernels::qwen::DispatchRunner;
use crate::kernels::stage::copy_exact;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tenta_tensor_parallel::flags::{FAILURE_BROKEN, FAILURE_TIMED_OUT, flag_offset};
use tenta_tensor_parallel::partition::{ExchangeAlgorithm, rank_tree_adds};

/// The values a row holds (Gemma 4 31B's hidden row), and the most rows an exchange holds.
const ROW_VALUES: usize = 5376;
const ROWS: usize = 4;
const BYTES: usize = ROWS * ROW_VALUES * 4;
/// Exchanges a step, and steps.
const EXCHANGES: usize = 16;
const STEPS: usize = 40;

/// **A card's partial of exchange `exchange` of step `step`**: values whose sums round, so a sum read from a stale or
/// half-landed slot shows.
fn partial(rank: usize, step: usize, exchange: usize) -> Vec<f32> {
    (0..ROWS * ROW_VALUES)
        .map(|value| {
            let seed = (rank * 7_919 + step * 104_729 + exchange * 1_299_709 + value * 31) as u32;
            let mixed = seed.wrapping_mul(2_654_435_761).rotate_left(13);
            (f64::from(mixed) / f64::from(u32::MAX) * 2.0 - 1.0) as f32 * 1.0e3
        })
        .collect()
}

/// One card's side of a group: its rank's slots, bank and block, and the host buffers its partials and sums lie in.
struct Side {
    slots: ReceiveSlots,
    signals: std::mem::ManuallyDrop<MemoryBuffer>,
    block: Arc<FlagBlock>,
    partial: MemoryBuffer,
    sources: MemoryBuffer,
    sums: MemoryBuffer,
}

const BANK: usize = EXCHANGES;

fn side(context: &NativeContext, group: TensorRank, cards: &GroupCards<'_>) -> io::Result<Side> {
    let mut sources = MemoryBuffer::allocate(
        context,
        (STEPS * EXCHANGES * BYTES) as u64,
        MemoryKind::HostData,
    )?;
    for step in 0..STEPS {
        for exchange in 0..EXCHANGES {
            sources.write_f32(
                (step * EXCHANGES + exchange) * BYTES,
                &partial(group.rank(), step, exchange),
            )?;
        }
    }
    let mut sums = MemoryBuffer::allocate(
        context,
        (STEPS * EXCHANGES * BYTES) as u64,
        MemoryKind::HostData,
    )?;
    sums.zero()?;
    Ok(Side {
        slots: ReceiveSlots::open(context, group, cards, BYTES as u64)?,
        signals: signal_bank(context, BANK, group, cards)?,
        block: Arc::new(FlagBlock::open(context, group, cards)?),
        partial: MemoryBuffer::allocate(context, BYTES as u64, MemoryKind::DeviceData)?,
        sources,
        sums,
    })
}

/// **Runs every step of a pair's exchanges of `rows` rows** over the flags (`flags`) or the gated road, and answers
/// the time an exchange took past the first step, both cards' sums checked against the host's.
fn run_pair(flags: bool, rows: usize, bf16: bool) -> io::Result<f64> {
    let (values, bytes) = (rows * ROW_VALUES, rows * ROW_VALUES * 4);
    let first = NativeContext::open(Device::First)?;
    let second = NativeContext::open(Device::Second)?;
    let cards = GroupCards::local(&[&first, &second]);
    let groups = [
        TensorRank::new(0, 2).expect("a pair"),
        TensorRank::new(1, 2).expect("a pair"),
    ];
    let sides = [
        side(&first, groups[0], &cards)?,
        side(&second, groups[1], &cards)?,
    ];
    let answers: Vec<TensorPeer> = sides
        .iter()
        .enumerate()
        .map(|(rank, side)| TensorPeer {
            rank,
            signals: side.signals.va(),
            received: side.slots.addresses(),
            roads: side.slots.roads(),
            logits: 0,
            flags: if flags { side.block.va() } else { 0 },
        })
        .collect();
    let maps: Vec<Arc<ExchangeMap>> = groups
        .iter()
        .map(|group| ExchangeMap::of(*group, &answers, BANK).map(Arc::new))
        .collect::<io::Result<_>>()?;
    for (side, map) in sides.iter().zip(&maps) {
        if let Some(road) = map.flags() {
            side.block.set_peers(road);
        }
    }
    assert_eq!(
        maps.iter().all(|map| map.flags().is_some()),
        flags,
        "the map hands off in the kernel exactly where every card answered a block"
    );
    let meeting = TensorMeeting::new(2);
    let adds: Arc<[_]> = rank_tree_adds(2).expect("a pair's adds").into();
    let took = std::thread::scope(|scope| -> io::Result<Duration> {
        let handles: Vec<_> = sides
            .iter()
            .enumerate()
            .map(|(rank, side)| {
                let (map, meeting, adds) = (
                    Arc::clone(&maps[rank]),
                    Arc::clone(&meeting),
                    Arc::clone(&adds),
                );
                let block = flags.then(|| Arc::clone(&side.block));
                let (partial, sources, sums) =
                    (side.partial.va(), side.sources.va(), side.sums.va());
                // the bank's first word, as an address: the thread arms its signals through it
                let bank = side.signals.host_word(0).map(|word| word.as_ptr() as usize);
                scope.spawn(move || -> io::Result<Duration> {
                    let device = if rank == 0 {
                        Device::First
                    } else {
                        Device::Second
                    };
                    let mut runner = DispatchRunner::open_on(NativeContext::open(device)?)?;
                    let mut started = Instant::now();
                    let mut publishing = Duration::ZERO;
                    for step in 0..STEPS {
                        if step == 1 {
                            started = Instant::now();
                        }
                        for slot in 0..BANK {
                            let bank = bank
                                .as_ref()
                                .map_err(|error| io::Error::new(error.kind(), error.to_string()))?;
                            // SAFETY: a signal's value word inside the bank, which outlives the thread
                            unsafe {
                                std::ptr::write_volatile(
                                    (bank + slot * SIGNAL_STRIDE + 8) as *mut u64,
                                    1,
                                );
                            }
                        }
                        meeting.wait()?;
                        let mut frame = GroupFrame::of(FrameParts {
                            rank,
                            partial,
                            tree: 0,
                            adds: Arc::clone(&adds),
                            map: Arc::clone(&map),
                            row_values: ROW_VALUES,
                            slot_bytes: BYTES as u64,
                            meeting: Arc::clone(&meeting),
                            algorithm: ExchangeAlgorithm::OneShot,
                            gathers: None,
                            width: rows,
                            remote: None,
                            bf16,
                            flag_block: block.clone(),
                        });
                        let mut plan = Vec::new();
                        for exchange in 0..EXCHANGES {
                            let at = ((step * EXCHANGES + exchange) * BYTES) as u64;
                            plan.push(copy_exact(partial, sources + at, bytes));
                            let parity = frame.next_parity();
                            let host = Instant::now();
                            frame.all_reduce(
                                &mut runner,
                                &mut plan,
                                (exchange, parity),
                                sums + at,
                                rows,
                            )?;
                            if step > 0 {
                                publishing += host.elapsed();
                            }
                        }
                        frame.finish(&mut runner, &plan)?;
                    }
                    eprintln!(
                        "flag-exchange-host rank={rank} flags={flags} rows={rows} publish_us_per_exchange={:.2}",
                        publishing.as_secs_f64() * 1.0e6 / ((STEPS - 1) * EXCHANGES) as f64
                    );
                    Ok(started.elapsed())
                })
            })
            .collect();
        let mut took = Duration::ZERO;
        for handle in handles {
            took = took.max(
                handle
                    .join()
                    .map_err(|_| io::Error::other("a card's thread panicked"))??,
            );
        }
        Ok(took)
    })?;
    let per_exchange = took.as_secs_f64() * 1.0e6 / ((STEPS - 1) * EXCHANGES) as f64;
    for (rank, side) in sides.iter().enumerate() {
        assert_eq!(
            side.block.record().code,
            0,
            "card {rank} left a failure record"
        );
        for step in 0..STEPS {
            for exchange in 0..EXCHANGES {
                let summed = side
                    .sums
                    .read_f32((step * EXCHANGES + exchange) * BYTES, values)?;
                let (own, other) = (
                    partial(rank, step, exchange),
                    partial(1 - rank, step, exchange),
                );
                for value in 0..values {
                    assert_eq!(
                        summed[value].to_bits(),
                        if bf16 {
                            round_bf16(own[value]) + round_bf16(other[value])
                        } else {
                            own[value] + other[value]
                        }
                        .to_bits(),
                        "card {rank} step {step} exchange {exchange} value {value} (flags {flags})"
                    );
                }
            }
        }
    }
    Ok(per_exchange)
}

/// **A pair's all-reduces over the flags are the host's sums, bit for bit, as the gated road's are**: forty steps of
/// sixteen exchanges, each a copy of a new partial, the exchange and the pair's add, so a parity, a count or a slot
/// read before its partial landed would show. The time an exchange took on each road is printed (diagnostic).
///
/// **Mutation caught:** a consumer that does not acquire at system scope behind the wait, or a wait that passes on
/// its own count (an unsigned comparison of the next count against a flag one behind), sums a stale slot.
#[test]
#[ignore = "needs both cards: run by hand under the three card locks"]
fn a_pairs_flag_exchanges_sum_as_the_host_does() -> io::Result<()> {
    for rows in [1, ROWS] {
        // alternated, twice each
        let mut times = [Vec::new(), Vec::new()];
        for _ in 0..2 {
            times[0].push(run_pair(true, rows, false)?);
            times[1].push(run_pair(false, rows, false)?);
        }
        println!(
            "flag-exchange rows={rows} exchanges_a_run={} flags_us_per_exchange={:.2?} gated_us_per_exchange={:.2?}",
            (STEPS - 1) * EXCHANGES,
            times[0],
            times[1]
        );
    }
    Ok(())
}

/// A value rounded to BF16 to nearest, ties to even, as the exchange packs it.
fn round_bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(rounded)
}

/// **The BF16 exchange over the flags** (the group's default): every sum is this card's partial rounded and the
/// peer's stored BF16 values, bit for bit, as the gated road's.
#[test]
#[ignore = "needs both cards: run by hand under the three card locks"]
fn a_pairs_bf16_flag_exchanges_sum_as_the_host_does() -> io::Result<()> {
    for rows in [1, ROWS] {
        run_pair(false, rows, true)?;
        run_pair(true, rows, true)?;
    }
    Ok(())
}

/// The pair's blocks, mapped into each other, and their contexts.
fn blocks() -> io::Result<(NativeContext, NativeContext, Arc<FlagBlock>, Arc<FlagBlock>)> {
    let first = NativeContext::open(Device::First)?;
    let second = NativeContext::open(Device::Second)?;
    let cards = GroupCards::local(&[&first, &second]);
    let own = Arc::new(FlagBlock::open(
        &first,
        TensorRank::new(0, 2).expect("a pair"),
        &cards,
    )?);
    let peer = Arc::new(FlagBlock::open(
        &second,
        TensorRank::new(1, 2).expect("a pair"),
        &cards,
    )?);
    Ok((first, second, own, peer))
}

/// Rank 0's handoff of exchange `count` over the pair's blocks, `mode` its bits, bounded by `budget`.
fn handoff(
    own: &FlagBlock,
    peer: &FlagBlock,
    count: u32,
    mode: u64,
    budget: Duration,
) -> crate::kernels::program::Dispatch {
    let road = super::FlagRoad {
        own: own.va(),
        peers: vec![(1, peer.va())],
    };
    own.set_peers(&road);
    road.bounded(count, mode, budget)
}

/// **A wait whose peer never raises ends within its budget with the record that fences the group by name**, and a
/// standing record ends the next wait at once. The record is the wait's alone: the raise reads nothing before it
/// stores (vLLM's one-stage order), so the next handoff still raises, and the host fences the group by the record.
///
/// **Mutation caught:** a wait with no budget (the test's submission outlives its deadline), a record written with its
/// code before its count (the count reads zero), a wait that does not read its own record first (it waits again).
#[test]
#[ignore = "needs both cards: run by hand under the three card locks"]
fn a_wait_whose_peer_never_raises_fences_by_name() -> io::Result<()> {
    let (first, _second, own, peer) = blocks()?;
    let mut runner = DispatchRunner::open_on(first)?;
    let started = Instant::now();
    runner.submit(&[handoff(
        &own,
        &peer,
        1,
        FLAGS_RAISE | FLAGS_WAIT,
        Duration::from_millis(200),
    )])?;
    let waited = started.elapsed();
    assert!(
        waited >= Duration::from_millis(200) && waited < Duration::from_secs(3),
        "the wait ended after {waited:?}, not at its budget"
    );
    let record = own.record();
    assert_eq!(
        (record.code, record.count, record.rank),
        (FAILURE_TIMED_OUT, 1, 1)
    );
    let refusal = own.refusal(0).expect("a record fences the group");
    assert!(
        refusal.starts_with(
            "the tensor-parallel group is broken: card 0's wait for exchange 1 from rank 1"
        ),
        "{refusal}"
    );
    assert_eq!(
        peer.word(flag_offset(0)),
        1,
        "the one raise before the record"
    );
    // a record standing: the next handoff neither raises nor waits
    let started = Instant::now();
    runner.submit(&[handoff(
        &own,
        &peer,
        2,
        FLAGS_RAISE | FLAGS_WAIT,
        Duration::from_secs(10),
    )])?;
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "a standing record ends the handoff at once"
    );
    assert_eq!(peer.word(flag_offset(0)), 2, "the raise reads no record");
    Ok(())
}

/// **A peer whose host broke up ends the wait on its record**, long before the budget, and the record names it.
///
/// **Mutation caught:** a wait that never reads the peers' records (it waits out its ten seconds).
#[test]
#[ignore = "needs both cards: run by hand under the three card locks"]
fn a_broken_peer_ends_the_wait_on_its_record() -> io::Result<()> {
    let (first, _second, own, peer) = blocks()?;
    peer.break_up(1);
    let mut runner = DispatchRunner::open_on(first)?;
    let started = Instant::now();
    runner.submit(&[handoff(&own, &peer, 1, FLAGS_WAIT, Duration::from_secs(10))])?;
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "the wait read the record"
    );
    let record = own.record();
    assert_eq!(
        (record.code, record.count, record.rank),
        (FAILURE_BROKEN, 1, 1)
    );
    assert!(
        own.refusal(0)
            .is_some_and(|refusal| refusal.contains("rank 1 failed its step"))
    );
    Ok(())
}

/// **A wait passes once its peer has raised the count it waits for**, and a wait for the next count does not.
///
/// **Mutation caught:** a wait that compares the flag with anything but the host's count (the second wait passes on
/// the first raise).
#[test]
#[ignore = "needs both cards: run by hand under the three card locks"]
fn a_wait_passes_on_its_peers_raise_and_counts() -> io::Result<()> {
    let (first, second, own, peer) = blocks()?;
    let mut raiser = DispatchRunner::open_on(second)?;
    let road = super::FlagRoad {
        own: peer.va(),
        peers: vec![(0, own.va())],
    };
    peer.set_peers(&road);
    raiser.submit(&[road.dispatch(1, FLAGS_RAISE)])?;
    let mut runner = DispatchRunner::open_on(first)?;
    runner.submit(&[handoff(
        &own,
        &peer,
        1,
        FLAGS_WAIT,
        Duration::from_millis(300),
    )])?;
    assert_eq!(own.record().code, 0);
    // the second wait finds no second raise: it times out on count 2
    runner.submit(&[handoff(
        &own,
        &peer,
        2,
        FLAGS_WAIT,
        Duration::from_millis(300),
    )])?;
    let record = own.record();
    assert_eq!((record.code, record.count), (FAILURE_TIMED_OUT, 2));
    Ok(())
}

/// **What the parts of an exchange cost on one card** (diagnostic, never a result): two hundred rounds of a row's copy
/// and add, then with a dispatch of four bytes between them, then with a handoff of no peer between them (its raise,
/// its wait and the system fences around it), each one plan, best of five.
#[test]
#[ignore = "needs the second card: a diagnostic, run by hand under its lock"]
fn the_handoffs_parts_cost() -> io::Result<()> {
    use crate::kernels::group::frame::tree_add;
    const ROUNDS: usize = 200;
    let card = NativeContext::open(Device::Second)?;
    let cards = GroupCards::local(&[&card]);
    // rank 1 of a pair whose rank 0's block the table places one flag below this one: its raise lands on the flag
    // its own wait reads, so the handoff runs whole on one card
    let block = FlagBlock::open(&card, TensorRank::new(1, 2).expect("a pair"), &cards)?;
    let road = super::FlagRoad {
        own: block.va(),
        peers: vec![(
            0,
            block.va() - tenta_tensor_parallel::flags::FLAG_STRIDE as u64,
        )],
    };
    block.set_peers(&road);
    let bytes = (ROW_VALUES * 4) as u64;
    let source = MemoryBuffer::allocate(&card, bytes, MemoryKind::DeviceData)?;
    let partial = MemoryBuffer::allocate(&card, bytes, MemoryKind::DeviceData)?;
    let sum = MemoryBuffer::allocate(&card, bytes, MemoryKind::DeviceData)?;
    let mut runner = DispatchRunner::open_on(card.clone())?;
    let round = |middle: Option<crate::kernels::program::Dispatch>| {
        let mut plan = Vec::new();
        for _ in 0..ROUNDS {
            plan.push(copy_exact(partial.va(), source.va(), ROW_VALUES * 4));
            if let Some(middle) = middle.clone() {
                plan.push(middle);
            }
            plan.push(tree_add(
                sum.va(),
                (partial.va(), source.va()),
                ROW_VALUES,
                0,
            ));
        }
        plan
    };
    let plans = [
        ("copy-add", round(None)),
        (
            "copy-tiny-add",
            round(Some(copy_exact(sum.va(), partial.va(), 4))),
        ),
        (
            "copy-handoff-add",
            round(Some(road.dispatch(1, FLAGS_RAISE | FLAGS_WAIT))),
        ),
    ];
    for (name, plan) in &plans {
        let mut best = Duration::MAX;
        for _ in 0..5 {
            best = best.min(runner.submit(plan)?);
        }
        println!(
            "handoff-parts {name} us_per_round={:.2}",
            best.as_secs_f64() * 1.0e6 / ROUNDS as f64
        );
    }
    Ok(())
}

/// **Diagnostic (TF-P02-140 stage 2, the overlap's risk): whether a plane's lines read before a handoff still serve
/// the product after it.** A load-only prefetch beside a flag wait pays only if the lines it reads outlive the wait's
/// system-scope invalidate. Over a rotation of `Q8_0` planes of a read product's shape that passes the card's L2 and
/// MALL together (so every round starts cold), each round's product is timed alone, behind the same product into a
/// scratch row (the prefetch's stand-in: every line of the plane read, almost nothing written), behind the handoff,
/// and behind both; once launched (the packet after a handoff acquires at system scope) and once folded into the
/// persistent program (the wait's own `global_inv` at system scope, then the grid barrier). The microseconds are the
/// best of five submissions of a chain of rounds, differences of chains: diagnostic, never a gate figure.
fn prefetch_probe(device: Device, road: &super::FlagRoad, prints: bool) -> io::Result<()> {
    use crate::kernels::phases::{FOLDED, LAUNCHES_ONLY};
    use crate::kernels::product::{Product, matrix_product};
    use crate::kernels::resident::{Kind, Plane, kernel_block_bytes};
    use std::sync::atomic::Ordering;
    const ROUNDS: usize = 40;
    let card = NativeContext::open(device)?;
    let mut runner = DispatchRunner::open_on(card.clone())?;
    for (rows, columns) in [(1_536_usize, 2_048_usize), (4_096, 2_048)] {
        let block_bytes = kernel_block_bytes(Kind::Q8);
        let plane = Plane {
            offset: 0,
            scales: 0,
            rows,
            groups: rows / 32,
            columns,
            kind: Kind::Q8,
            bytes: rows / 32 * 32 * (columns / 256) * block_bytes,
            block_bytes,
            group_shift: 5,
            tensor_scale: 1.0,
        };
        // past 72 MB of L2 and MALL: each round's plane was last read a full rotation ago
        let count = (160 << 20) / plane.bytes + 1;
        let planes: Vec<MemoryBuffer> = (0..count)
            .map(|_| MemoryBuffer::allocate(&card, plane.bytes as u64, MemoryKind::DeviceData))
            .collect::<io::Result<_>>()?;
        let activation =
            MemoryBuffer::allocate(&card, (columns * 2) as u64, MemoryKind::DeviceData)?;
        let output = MemoryBuffer::allocate(&card, (rows * 4) as u64, MemoryKind::DeviceData)?;
        let scratch = MemoryBuffer::allocate(&card, (rows * 4) as u64, MemoryKind::DeviceData)?;
        let product = |weights: u64, into: u64| {
            matrix_product(Product {
                plane,
                weights,
                scales: 0,
                output: into,
                activation: activation.va(),
                tokens: 1,
                residual: 0,
                accumulate: false,
                narrow_long: false,
            })
        };
        let chain = |prefetch: bool, handoff: bool, measured: bool| -> io::Result<Vec<_>> {
            let mut plan = Vec::new();
            for round in 0..ROUNDS {
                let weights = planes[round % count].va();
                if prefetch {
                    plan.push(product(weights, scratch.va())?);
                }
                if handoff {
                    plan.push(road.dispatch(1, FLAGS_RAISE | FLAGS_WAIT));
                }
                if measured {
                    plan.push(product(weights, output.va())?);
                }
            }
            Ok(plan)
        };
        for launched in [true, false] {
            LAUNCHES_ONLY.store(launched, Ordering::Relaxed);
            let folds_before = FOLDED.load(Ordering::Relaxed);
            let mut best = |plan: &[crate::kernels::program::Dispatch]| -> io::Result<f64> {
                let mut best = Duration::MAX;
                for _ in 0..5 {
                    best = best.min(runner.submit(plan)?);
                }
                Ok(best.as_secs_f64() * 1.0e6 / ROUNDS as f64)
            };
            let cold = best(&chain(false, false, true)?)?;
            let prefetched = best(&chain(true, false, true)?)? - best(&chain(true, false, false)?)?;
            let behind_wait =
                best(&chain(false, true, true)?)? - best(&chain(false, true, false)?)?;
            let prefetched_behind_wait =
                best(&chain(true, true, true)?)? - best(&chain(true, true, false)?)?;
            let folds = FOLDED.load(Ordering::Relaxed) - folds_before;
            if prints {
                println!(
                    "prefetch-probe road={} folds={folds} rows={rows} columns={columns} plane_bytes={} planes={count} \
                     us: cold={cold:.2} after_prefetch={prefetched:.2} after_wait={behind_wait:.2} \
                     after_prefetch_and_wait={prefetched_behind_wait:.2}",
                    if launched { "launched" } else { "folded" },
                    plane.bytes
                );
            }
        }
        LAUNCHES_ONLY.store(false, Ordering::Relaxed);
    }
    Ok(())
}

/// [`prefetch_probe`] on one card, its handoff a self-handoff: rank 1 of a pair whose rank 0's flag sits one stride
/// below its own.
#[test]
#[ignore = "opens /dev/kfd: the second R9700, under its lock"]
fn a_planes_lines_read_before_a_handoff_serve_the_product_after_it() -> io::Result<()> {
    let card = NativeContext::open(Device::Second)?;
    let cards = GroupCards::local(&[&card]);
    let block = FlagBlock::open(&card, TensorRank::new(1, 2).expect("a pair"), &cards)?;
    let road = super::FlagRoad {
        own: block.va(),
        peers: vec![(
            0,
            block.va() - tenta_tensor_parallel::flags::FLAG_STRIDE as u64,
        )],
    };
    block.set_peers(&road);
    prefetch_probe(Device::Second, &road, true)
}

/// [`prefetch_probe`] on the pair, each card's handoff its peer's: both ranks run the same chains, rank 0 prints.
#[test]
#[ignore = "needs both cards: run by hand under the three card locks"]
fn a_planes_lines_read_before_a_pairs_handoff_serve_the_product_after_it() -> io::Result<()> {
    let (_first, _second, own, peer) = blocks()?;
    let roads = [
        super::FlagRoad {
            own: own.va(),
            peers: vec![(1, peer.va())],
        },
        super::FlagRoad {
            own: peer.va(),
            peers: vec![(0, own.va())],
        },
    ];
    own.set_peers(&roads[0]);
    peer.set_peers(&roads[1]);
    std::thread::scope(|scope| {
        let handles: Vec<_> = roads
            .iter()
            .enumerate()
            .map(|(rank, road)| {
                let device = if rank == 0 {
                    Device::First
                } else {
                    Device::Second
                };
                scope.spawn(move || prefetch_probe(device, road, rank == 0))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank's thread"))
            .collect::<io::Result<Vec<()>>>()
    })?;
    Ok(())
}
