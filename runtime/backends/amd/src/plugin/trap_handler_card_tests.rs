// =============================================================================
// File: trap_handler_card_tests.rs
// Description: The driver's trap handler page stays mapped on every card this process uses, through an idle stretch past the card's autosuspend at the open, mid-serve with queues alive, and with a model loaded and nothing running, on the pair and on each card alone; the card's runtime power state is read from sysfs across every stretch.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib plugin::trap_handler_card_tests::the_trap_handler_page_stays_on_both_cards_of_the_pair -- --ignored --exact --nocapture
// =============================================================================

//! **Why** (`evidence/TF-P02-104/amd-card1-fault-20261120.md`): `0000:07:00.0` runtime-suspends
//! after 5 s idle, and a card that suspended between this process's `ACQUIRE_VM` and its first
//! allocation on it came back without the driver's trap handler page; the next wave that trapped
//! faulted fetching it and the card reset the process's queues. What holds every card awake now is
//! KFD's runtime power reference of the process on the card, taken by the page
//! [`crate::memory::CardHold`] allocates on the line after the acquire and kept until the process
//! ends.
//!
//! **What each test holds, on every card it uses:**
//!
//! - **(i) idle at the open**: the process's first open (asserted), then an idle stretch past the
//!   card's autosuspend (its own `autosuspend_delay_ms` plus 2 s, at least 7 s), then the first
//!   allocation and a load of the handler's page. Without the hold this is the failing case: card 1
//!   read the page 0 of 3 times after 12 s.
//! - **(ii) mid-serve, queues alive**: the queues of (i) load the page, sit idle at least 15 s (three
//!   autosuspend delays at the least), and load it again.
//! - **(iii) a model loaded, nothing running**: the queues of (i) and (ii) given back, the Qwen 3.8
//!   27B MXFP4 file loaded over these cards (a tensor group of the pair, or the one card) and a
//!   prompt prefilled; an idle stretch as long as (ii)'s with no queue busy; then a load of the page
//!   on a new queue of each card, and the same prompt on another seat answering the first row bit for
//!   bit.
//!
//! Around every stretch the card's `power/runtime_status` reads `active` and its
//! `power/runtime_suspended_time` has not moved (read only; nothing is written). A card the driver
//! never suspends (`control=on`, or a card held awake by a display) passes trivially: the open's
//! line prints `vacuous=yes` where `control` is not `auto` (never asserted).
//!
//! **One test a process**: (i) is the process's first open, so each test runs alone (`--exact`); a
//! test that finds a card already opened refuses by name. A red answer faults the card and resets
//! the process's queues.

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::vision_card_tests::{Host, path};
use crate::discovery::Device;
use crate::queue::NativeQueue;
use crate::queue::trap_probe::handler_words;
use crate::submit::NativeContext;
use std::time::Duration;

/// The card's runtime power state, read from its sysfs directory.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Power {
    control: String,
    status: String,
    autosuspend_ms: u64,
    suspended_ms: u64,
    active_ms: u64,
}

fn power(context: &NativeContext) -> Power {
    let directory = format!(
        "/sys/class/drm/renderD{}/device/power",
        context.profile().drm_render_minor
    );
    let text = |name: &str| {
        std::fs::read_to_string(format!("{directory}/{name}"))
            .unwrap_or_else(|error| panic!("{directory}/{name}: {error}"))
            .trim()
            .to_string()
    };
    let number = |name: &str| {
        text(name)
            .parse::<u64>()
            .unwrap_or_else(|error| panic!("{directory}/{name}: {error}"))
    };
    Power {
        control: text("control"),
        status: text("runtime_status"),
        autosuspend_ms: number("autosuspend_delay_ms"),
        suspended_ms: number("runtime_suspended_time"),
        active_ms: number("runtime_active_time"),
    }
}

/// The cards a test uses, each with its context.
struct Cards {
    cards: Vec<(Device, NativeContext)>,
}

impl Cards {
    fn powers(&self) -> Vec<Power> {
        self.cards
            .iter()
            .map(|(_, context)| power(context))
            .collect()
    }

    /// **An idle stretch of `idle`, held**: every card active before and after, its suspended time
    /// unmoved.
    fn idle(&self, case: &str, idle: Duration) {
        let before = self.powers();
        std::thread::sleep(idle);
        let after = self.powers();
        for ((device, context), (before, after)) in
            self.cards.iter().zip(before.iter().zip(after.iter()))
        {
            println!(
                "trap-handler {case} card={} gpu_id={} idle_ms={} before={before:?} after={after:?}",
                device.bdf(),
                context.gpu_id(),
                idle.as_millis()
            );
            assert_eq!(
                (before.status.as_str(), after.status.as_str()),
                ("active", "active"),
                "{case}: {} was active across the stretch",
                device.bdf()
            );
            assert_eq!(
                before.suspended_ms,
                after.suspended_ms,
                "{case}: {} did not suspend in the stretch",
                device.bdf()
            );
        }
    }

    /// The handler's first words on every card, through `queues` (one a card), all one answer.
    fn handler_on_every_card(&self, case: &str, queues: &mut [NativeQueue]) -> [u32; 4] {
        let mut first: Option<[u32; 4]> = None;
        for ((device, context), queue) in self.cards.iter().zip(queues.iter_mut()) {
            let words = handler_words(context, queue)
                .unwrap_or_else(|error| panic!("{case}: {}: {error}", device.bdf()));
            println!(
                "trap-handler {case} card={} handler_words={words:08x?}",
                device.bdf()
            );
            if let Some(first) = first {
                assert_eq!(words, first, "{case}: every card holds one handler");
            }
            first = Some(words);
        }
        first.expect("at least one card")
    }

    fn queues(&self) -> Vec<NativeQueue> {
        self.cards
            .iter()
            .map(|(device, context)| {
                NativeQueue::create(context)
                    .unwrap_or_else(|error| panic!("a queue on {}: {error}", device.bdf()))
            })
            .collect()
    }
}

/// **(i), (ii) and (iii) on `devices`**; `devices` is the pair (a tensor group) or one card.
fn the_page_stays(devices: &[Device]) {
    assert!(
        !crate::submit::a_card_was_opened(),
        "(i) measures the process's first open: run this test alone (--exact)"
    );
    let pair = devices.len() == 2;
    devices[0].select();
    let _lock = executor::plugin_lock();
    executor::reset();
    let cards = Cards {
        cards: devices
            .iter()
            .map(|device| {
                let context = NativeContext::open(*device)
                    .unwrap_or_else(|error| panic!("{}: {error}", device.bdf()));
                (*device, context)
            })
            .collect(),
    };
    let delay = cards
        .powers()
        .iter()
        .map(|power| power.autosuspend_ms)
        .max()
        .unwrap_or(5_000);
    let at_open = Duration::from_millis(delay + 2_000).max(Duration::from_secs(7));
    let serving = Duration::from_millis(3 * delay).max(Duration::from_secs(16));
    for ((device, context), power) in cards.cards.iter().zip(cards.powers()) {
        // a card the driver never runtime-suspends holds its page whatever this process does
        let vacuous = if power.control == "auto" { "no" } else { "yes" };
        let hold = context.card_hold().expect("the card's hold");
        assert_eq!(
            hold.gpu_id(),
            context.gpu_id(),
            "the hold binds its own card"
        );
        println!(
            "trap-handler open card={} gpu_id={} control={} autosuspend_ms={} vacuous={vacuous} \
             hold={:?}",
            device.bdf(),
            context.gpu_id(),
            power.control,
            power.autosuspend_ms,
            hold
        );
    }

    // (i) idle past the autosuspend at the open, then the first allocation
    cards.idle("(i) at-open", at_open);
    let mut queues = cards.queues();
    let words = cards.handler_on_every_card("(i) at-open", &mut queues);

    // (ii) mid-serve: the same queues, idle, then the page again
    cards.idle("(ii) queues-alive", serving);
    assert_eq!(
        cards.handler_on_every_card("(ii) queues-alive", &mut queues),
        words
    );
    drop(queues);

    // (iii) a model loaded over these cards, no queue busy
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open_card(devices[0])
    };
    let (text, vocabulary, prompts) =
        try_load_qwen_spanning(&mut host, &qwen, 2, 4_096, pair, 2_048)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let prompt = &prompts[0];
    let prefill = |host: &mut Host, slot: u32| {
        host.fresh_seat(&text, slot, prompt.len() as u64 + 8);
        host.prefill(&text, slot, 0, prompt, true, vocabulary)
            .unwrap_or_else(|status| panic!("prefill on seat {slot}: {status:?}"))
            .expect("a deciding chunk answers its row")
    };
    let before = prefill(&mut host, 0);
    cards.idle("(iii) model-loaded", serving);
    let mut queues = cards.queues();
    assert_eq!(
        cards.handler_on_every_card("(iii) model-loaded", &mut queues),
        words
    );
    drop(queues);
    let after = prefill(&mut host, 1);
    assert!(
        before
            .iter()
            .zip(&after)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "(iii): the prompt after the stretch answers the row before it"
    );
    println!(
        "trap-handler done cards={} handler_words={words:08x?} prompt_tokens={}",
        devices
            .iter()
            .map(|device| device.bdf())
            .collect::<Vec<_>>()
            .join(","),
        prompt.len()
    );
    Device::First.select();
}

/// **The pair**: both cards used, the model a tensor group of the two.
#[test]
#[ignore = "opens /dev/kfd on both cards, faults a card whose handler page is gone, and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn the_trap_handler_page_stays_on_both_cards_of_the_pair() {
    the_page_stays(&[Device::First, Device::Second]);
}

/// **`0000:07:00.0` alone**, the card that runtime-suspends.
#[test]
#[ignore = "opens /dev/kfd, faults a card whose handler page is gone, and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn the_trap_handler_page_stays_on_the_second_card_alone() {
    the_page_stays(&[Device::Second]);
}

/// **`0000:03:00.0` alone.**
#[test]
#[ignore = "opens /dev/kfd, faults a card whose handler page is gone, and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn the_trap_handler_page_stays_on_the_first_card_alone() {
    the_page_stays(&[Device::First]);
}
