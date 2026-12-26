// =============================================================================
// File: card.rs
// Description: The one seam between the plugin's bookkeeping and a card: what the executor asks of
//              a card, and its implementation over the CUDA driver layer.
// Example: let card = DriverCards::default().open(0)?;
// =============================================================================

//! The executor owns handles, generations, events, lifecycle and every refusal; a card owns bytes.
//! Keeping the two apart behind [`CardPort`] is what lets the bookkeeping be tested on a machine
//! with no card (the tests implement the port over host memory), while the plugin itself only
//! ever runs over [`DriverCards`].
//!
//! Every operation of [`DriverCards`] **completes inside its call**: a copy is followed by a
//! context synchronize before it answers, so the event the executor hands back is truthfully
//! complete and `async_copy` stays false.

use crate::driver::{Card, CardInfo, DeviceBuffer, Driver, DriverError, host_available_memory};
use crate::plugin::error::NvidiaRefusal;
use crate::plugin::error::NvidiaResult;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// What the plugin reads of an opened card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardFacts {
    pub(crate) total_memory: u64,
    pub(crate) compute_capability: (u32, u32),
    pub(crate) pci_domain: u32,
    pub(crate) pci_bus: u32,
    pub(crate) pci_device: u32,
    /// Whether the card shares the host's memory (the GB10).
    pub(crate) integrated: bool,
    /// **The card's free memory when the facts were read** (`cuMemGetInfo`, every process's allocations counted), where
    /// the facts come from an opened card; `None` for facts of a card's description alone.
    pub(crate) free_now: Option<u64>,
    /// **The free memory the placement report states for a card that shares the host's memory**
    /// (`Card::report_free`: what it had before the backend took anything, less what the backend holds); `None` for a
    /// discrete card and for facts of a card's description alone.
    pub(crate) report_free: Option<u64>,
}

impl CardFacts {
    pub(crate) const fn of(info: &CardInfo) -> Self {
        Self {
            total_memory: info.total_memory,
            compute_capability: info.compute_capability,
            pci_domain: info.pci_domain,
            pci_bus: info.pci_bus,
            pci_device: info.pci_device,
            integrated: info.integrated,
            free_now: None,
            report_free: None,
        }
    }

    /// The facts of the opened `card`, its free memory read now.
    pub(crate) fn of_card(card: &crate::driver::Card) -> Self {
        Self {
            free_now: card.measured_free_memory().ok(),
            report_free: card.report_free(),
            ..Self::of(card.info())
        }
    }
}

/// **The backstop of a card that shares the host's memory, said after a load** (a seal, a drafter's attach): the
/// driver's count of this process's card memory beside what the card's ledger accounts for, their difference and the
/// slack, one line of figures a seal or attach (where the driver's count cannot be read now, which figure the card's
/// reports run on instead and its last value: `driver=unread source=driver|ledger held=last-known bytes=..`). It refuses nothing: the placement report reads the driver's count
/// (`Card::report_free`), so it is right whatever this line says, and the line is what shows that the ledger, or a
/// price behind it, is not yet the whole of what the backend holds.
///
/// The slack is a granule of 2 MiB a pool account of the ledger and one more (`DeviceLedger::accounts` counts the
/// pool accounts; each account is charged in whole granules): a figure beside the difference, not a bound the
/// backend claims to meet today. **No named line is said for a difference past it yet**: the ledger does not hold
/// both engines' pools, recurrent arenas, verify lanes and saved sets where they are cut whole for the seats, the
/// drafter's load, or whatever of the decode graphs the driver keeps on the card, so such a line would fire on
/// every start and teach its readers to ignore it. It comes with the slice that puts those on the ledger, when it
/// can mean that something new is unaccounted.
pub(crate) fn say_card_held(card: &crate::driver::Card, when: &str) {
    if !card.info().integrated {
        return;
    }
    let ledger = card.ledger();
    let accounted = ledger.backed();
    let Some(driver) = card.process_memory() else {
        // the driver's count cannot be read now: say which figure the card's reports run on, so a card on a kept
        // count, or on the ledger, is visible at each load
        match card.held_source() {
            Some((source, held)) => eprintln!(
                "tenta-backend-nvidia card_held when={when} driver=unread source={source} held=last-known \
                 bytes={held} accounted={accounted}"
            ),
            None => eprintln!(
                "tenta-backend-nvidia card_held when={when} driver=unread source=none accounted={accounted}"
            ),
        }
        return;
    };
    let slack = (ledger.accounts() as u64 + 1) * crate::driver::CLASS_GRANULE;
    let difference = i128::from(driver) - i128::from(accounted);
    eprintln!(
        "tenta-backend-nvidia card_held when={when} driver={driver} accounted={accounted} difference={difference} \
         slack={slack}"
    );
}

/// What the executor asks of a card. Offsets and lengths are checked by the executor before any of
/// these is called; an implementation may still refuse them.
pub(crate) trait CardPort {
    /// One opened card, shared by every device handle on it.
    type Card: Clone;
    /// One allocation of device memory, released on drop.
    type Buffer;

    /// How many cards there are. Loads the driver on first use.
    fn device_count(&mut self) -> NvidiaResult<u32>;
    /// Opens card `ordinal`.
    fn open(&mut self, ordinal: u32) -> NvidiaResult<Self::Card>;
    /// What the plugin reads of an opened card.
    fn facts(card: &Self::Card) -> CardFacts;
    /// Allocates `bytes` (nonzero) bytes on the card.
    fn alloc(card: &Self::Card, bytes: usize) -> NvidiaResult<Self::Buffer>;
    /// Writes host bytes at `offset`, complete on return.
    fn write(buffer: &Self::Buffer, offset: usize, bytes: &[u8]) -> NvidiaResult<()>;
    /// Reads bytes at `offset` into host memory, complete on return.
    fn read(buffer: &Self::Buffer, offset: usize, into: &mut [u8]) -> NvidiaResult<()>;
    /// Copies the first `bytes` bytes of `from` into `to`, complete on return.
    fn copy(to: &Self::Buffer, from: &Self::Buffer, bytes: usize) -> NvidiaResult<()>;
    /// Zeroes the whole buffer, complete on return.
    fn zero(buffer: &Self::Buffer) -> NvidiaResult<()>;
    /// **The card's ordinary memory account** (ADR-0069 step 2a): the memory API's allocations charged to the card's
    /// ledger, at most `rows` live of at most `most` bytes each; `None` where it cannot be opened.
    fn ordinary_account(
        card: &Self::Card,
        rows: u32,
        most: u64,
    ) -> Option<&tenta_cache::device_ledger::Account>;
}

/// **What an operator reads where the driver has no memory for a card's own state.** The word the plugin answers says busy, and what
/// is short may be neither the card's memory nor the host's: the driver's kernel side needs whole pieces, and a host in use for
/// days has its free memory in small ones. `host` is what the host has available, and its `/proc/buddyinfo`.
fn no_room_to_open(ordinal: u32, call: &str, host: (Option<u64>, Option<&str>)) -> String {
    let available = host.0.map_or_else(String::new, |bytes| {
        format!("; the host has {bytes} B available")
    });
    let pieces = host.1.map_or_else(String::new, |text| {
        let (mut large, mut small) = (0_u64, 0_u64);
        for line in text.lines() {
            // "Node 0, zone   Normal" and how many free pieces of 1, 2, 4, ... pages there are
            let counts = line.split_whitespace().skip(4).enumerate();
            for (order, count) in counts.filter_map(|(at, n)| Some((at, n.parse::<u64>().ok()?))) {
                *(if order < 9 { &mut small } else { &mut large }) += count;
            }
        }
        format!(", in {large} free pieces of 512 pages and more and {small} smaller ones")
    });
    format!(
        "tenta-backend-nvidia open refused: the driver answered out of memory for card {ordinal} ({call}){available}{pieces}"
    )
}

/// How long an open that the driver has no memory for is tried again, and the pause between two tries.
const OPEN_AGAIN: (Duration, Duration) = (Duration::from_secs(5), Duration::from_millis(100));

/// **Open a card, and again while the driver answers that it is out of memory**, for the first span of `again` with its second
/// between two tries. A start of a server on one GB10 was refused so with 121 GB free, went on without its drafter, and opened the
/// same card for its model a moment later. Every other refusal is answered at once. The tries that were refused and the time they
/// took are the second answer.
fn open_again<T>(
    again: (Duration, Duration),
    mut open: impl FnMut() -> Result<T, DriverError>,
) -> (Result<T, DriverError>, (u32, Duration)) {
    let (begin, mut refused) = (Instant::now(), 0);
    loop {
        let answer = open();
        let short = answer.as_ref().is_err_and(DriverError::is_out_of_memory);
        refused += u32::from(short);
        let took = begin.elapsed();
        if !short || took + again.1 > again.0 {
            return (answer, (refused, took));
        }
        std::thread::sleep(again.1);
    }
}

/// The cards of this process, through the CUDA driver.
#[derive(Default)]
pub(crate) struct DriverCards {
    driver: Option<Arc<Driver>>,
}

impl DriverCards {
    fn driver(&mut self) -> Result<Arc<Driver>, DriverError> {
        if let Some(driver) = &self.driver {
            return Ok(Arc::clone(driver));
        }
        let driver = Driver::load()?;
        self.driver = Some(Arc::clone(&driver));
        Ok(driver)
    }
}

/// The `dlopen` refusal of the driver layer: no driver library on this machine.
const NO_DRIVER_LIBRARY: &str = "dlopen";
/// CUDA's `CUDA_ERROR_NO_DEVICE`: a driver with no card.
const CUDA_ERROR_NO_DEVICE: i32 = 100;

/// Every write and copy is followed by a synchronize of the card it landed on, so it is complete
/// when the call answers.
fn settled(card: &Card, result: Result<(), DriverError>) -> NvidiaResult<()> {
    result?;
    card.synchronize()?;
    Ok(())
}

impl CardPort for DriverCards {
    type Card = Arc<Card>;
    type Buffer = DeviceBuffer;

    fn device_count(&mut self) -> NvidiaResult<u32> {
        match self.driver().and_then(|driver| driver.device_count()) {
            Ok(count) => Ok(count),
            // A machine with no driver library, or a driver with no card, has no device: the
            // empty list is the answer, not a refusal.
            Err(error) if error.call == NO_DRIVER_LIBRARY || error.code == CUDA_ERROR_NO_DEVICE => {
                Ok(0)
            }
            Err(error) => Err(error.into()),
        }
    }

    fn open(&mut self, ordinal: u32) -> NvidiaResult<Self::Card> {
        let driver = self.driver()?;
        let (card, (refused, took)) = open_again(OPEN_AGAIN, || driver.open(ordinal));
        let seconds = took.as_secs_f64();
        let card = card.inspect_err(|error| {
            if error.is_out_of_memory() {
                let pieces = std::fs::read_to_string("/proc/buddyinfo").ok();
                let host = (host_available_memory(), pieces.as_deref());
                let said = no_room_to_open(ordinal, error.call, host);
                eprintln!("{said}; tried {refused} times in {seconds:.1} s");
            }
        })?;
        if refused > 0 {
            eprintln!(
                "tenta-backend-nvidia open late: the driver answered out of memory for card {ordinal} {refused} times, and \
                 opened it after {seconds:.1} s"
            );
        }
        // the stream wait the disk tier is listed on is probed once at the open, its verdict kept on the card and said on stderr; any refusal
        // leaves the disk tier unlisted, but a wait still queued holds every later host copy and free of the card
        if card
            .stream_wait_gate()
            .is_err_and(|name| name == crate::driver::STREAM_WAIT_STUCK)
        {
            eprintln!(
                "tenta-backend-nvidia open refused: the card's copy stream holds a wait on a host word it never released"
            );
            return Err(NvidiaRefusal::Driver {
                call: "cuStreamWaitValue32",
                code: -1,
            });
        }
        Ok(card)
    }

    fn facts(card: &Self::Card) -> CardFacts {
        CardFacts::of_card(card)
    }

    fn alloc(card: &Self::Card, bytes: usize) -> NvidiaResult<Self::Buffer> {
        Ok(card.alloc(bytes)?)
    }

    fn write(buffer: &Self::Buffer, offset: usize, bytes: &[u8]) -> NvidiaResult<()> {
        let view = buffer.view(offset, bytes.len())?;
        settled(buffer.card(), view.write(bytes))
    }

    fn read(buffer: &Self::Buffer, offset: usize, into: &mut [u8]) -> NvidiaResult<()> {
        let view = buffer.view(offset, into.len())?;
        settled(buffer.card(), view.read(into))
    }

    fn copy(to: &Self::Buffer, from: &Self::Buffer, bytes: usize) -> NvidiaResult<()> {
        // The executor only pairs allocations of one device, so both buffers are on `to`'s card.
        settled(to.card(), to.copy_from(from, bytes))
    }

    fn zero(buffer: &Self::Buffer) -> NvidiaResult<()> {
        settled(buffer.card(), buffer.fill(0))
    }

    fn ordinary_account(
        card: &Self::Card,
        rows: u32,
        most: u64,
    ) -> Option<&tenta_cache::device_ledger::Account> {
        card.ordinary_account(rows, most)
    }
}

/// **The test cards a card test may open, or `None` with the test named as SKIPPED** where fewer than `least` are this
/// machine's: the cards `TENTA_NVIDIA_TP_CARDS` lists (each must be this machine's, else the test fails), else the test's
/// own `default` list held to the cards the driver counts, and on a machine of one card that list misses, that card. A
/// machine with no driver library or no card skips ([`DriverCards::device_count`]'s rule); any other driver refusal fails.
#[cfg(test)]
pub(crate) fn test_cards_or_skip(default: &[u32], least: usize) -> Option<Vec<u32>> {
    let name = std::thread::current()
        .name()
        .unwrap_or("a card test")
        .to_owned();
    let count = DriverCards::default()
        .device_count()
        .unwrap_or_else(|error| panic!("{name}: the driver counts no cards: {error}"));
    let listed: Option<Vec<u32>> = std::env::var("TENTA_NVIDIA_TP_CARDS").ok().map(|cards| {
        cards
            .split(',')
            .map(|c| c.trim().parse().expect("a card ordinal"))
            .collect()
    });
    let cards = match listed {
        Some(listed) if count > 0 => {
            let missing: Vec<u32> = listed.iter().copied().filter(|&o| o >= count).collect();
            assert!(
                missing.is_empty(),
                "{name}: TENTA_NVIDIA_TP_CARDS names cards {missing:?} this machine of {count} cards does not have"
            );
            listed
        }
        Some(_) => Vec::new(),
        None => {
            let mut cards: Vec<u32> = default.iter().copied().filter(|&o| o < count).collect();
            if cards.is_empty() && count == 1 {
                cards.push(0);
            }
            cards
        }
    };
    if cards.len() < least {
        skipped!(
            "needs {least} test cards (TENTA_NVIDIA_TP_CARDS, else {default:?}); this machine has {count} \
             cards and {} of them are listed",
            cards.len()
        );
        return None;
    }
    Some(cards)
}

/// **A probe of the stream wait at the card's open, through the plugin's opener**, with the probe's faults.
#[cfg(test)]
mod stream_wait_open_tests {
    use super::{CardPort, DriverCards, no_room_to_open};
    use super::{Duration, open_again};
    use crate::driver::DriverError;
    use crate::driver::ffi::{PROBE_FAULT, ProbeFault, STREAM_WAIT_NOT_RELEASED};
    use crate::plugin::error::NvidiaRefusal;
    use crate::plugin::precision::listed_rows;
    use std::sync::atomic::Ordering;
    use tenta_device::plugin::repr::precision_role as role;

    /// Opens card 0 under `fault`, the fault cleared after.
    fn open_under(
        fault: ProbeFault,
    ) -> crate::plugin::error::NvidiaResult<std::sync::Arc<crate::driver::Card>> {
        PROBE_FAULT.store(fault as u8, Ordering::Release);
        let opened = DriverCards::default().open(0);
        PROBE_FAULT.store(ProbeFault::None as u8, Ordering::Release);
        opened
    }

    /// **A wait the first write does not release, and the host's second write does, leaves the card serving**: the
    /// open answers the card, the verdict is `not-released-by-the-device`, and role 21 is not listed for it.
    /// **Mutation.** Leave out the host's releasing write: the wait stays queued and the open is refused.
    #[test]
    #[ignore = "opens a GPU"]
    fn a_wait_the_host_releases_leaves_the_card_open_without_the_disk_tier() {
        let card = open_under(ProbeFault::FirstWriteMissed).expect("the card opens");
        let verdict = card.stream_wait_gate();
        assert_eq!(verdict, Err(STREAM_WAIT_NOT_RELEASED.to_owned()));
        assert!(
            !listed_rows(verdict.is_ok())
                .iter()
                .any(|row| row.role == role::KV_DISK_STORE)
        );
    }

    /// **A wait no write releases fails the card's open by name**: a wait still queued would hold every later host copy
    /// and free of the card. **Mutation.** Answer the stuck wait as a refused gate: the card opens.
    #[test]
    #[ignore = "opens a GPU and leaves a wait queued on it for the process's life"]
    fn a_wait_no_write_releases_fails_the_open() {
        assert!(matches!(
            open_under(ProbeFault::NoWriteReleases),
            Err(NvidiaRefusal::Driver {
                call: "cuStreamWaitValue32",
                ..
            })
        ));
    }

    /// **Mutations caught:** an open refused for good at the first word, a try behind the bound, another refusal tried again.
    #[test]
    fn an_open_is_tried_again_only_for_memory_and_for_a_bounded_time() {
        let refusal = |code| DriverError {
            call: "cuDevicePrimaryCtxRetain",
            code,
            name: String::new(),
            log: String::new(),
        };
        let [bound, pause] = [200, 10].map(Duration::from_millis);
        let run = |code, until: u32| {
            let mut tries = 0;
            let (answer, (refused, took)) = open_again((bound, pause), || {
                tries += 1;
                if tries < until {
                    Err(refusal(code))
                } else {
                    Ok(tries)
                }
            });
            (answer.ok(), refused, tries, took)
        };
        assert!(refusal(2).is_out_of_memory() && !refusal(1).is_out_of_memory());
        assert!(matches!(run(2, 1), (Some(1), 0, 1, _)));
        assert!(matches!(run(2, 4), (Some(4), 3, 4, _)));
        assert!(matches!(run(1, 4), (None, 0, 1, _)));
        let (answer, refused, tries, took) = run(2, u32::MAX);
        assert!(answer.is_none() && refused == tries && tries > 1);
        assert!(took < bound + Duration::from_secs(2), "{took:?}");
    }

    #[test]
    fn an_open_without_memory_names_the_driver_and_the_hosts_pieces() {
        let pieces = "Node 0, zone      DMA      1      0      2      0      0      0      0      0      0      3      1\n\
                      Node 0, zone   Normal 152841      0      0      0      0      0      0      0      0      0      4\n";
        assert_eq!(
            no_room_to_open(0, "cuDevicePrimaryCtxRetain", (Some(115), Some(pieces))),
            "tenta-backend-nvidia open refused: the driver answered out of memory for card 0 (cuDevicePrimaryCtxRetain); the host \
             has 115 B available, in 8 free pieces of 512 pages and more and 152844 smaller ones"
        );
        let bare = no_room_to_open(1, "cuInit", (None, None));
        assert!(bare.ends_with("for card 1 (cuInit)"), "{bare}");
    }
}
