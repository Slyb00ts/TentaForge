// =============================================================================
// File: darwin_profile_tests.rs
// Description: The accepted ADR-0035 Darwin entry profile (2026-10-05) and the Linux frame it sits
//              beside: the startup observation on this target, its refusal and reentry rules, the
//              limit encoding, the controller-thread observation and its Darwin encoding.
// Example: cargo test -p tenta-device --features fixture darwin_profile
// =============================================================================

use super::ffi;
use super::hosting::{
    BootstrapCause, BootstrapLimit, BootstrapObservation, BootstrapOperation,
    decode_bootstrap_limit,
};
use super::source_parent_gate::{SourceGateRefusal, SourceThreadObservation};

const DARWIN: bool = cfg!(all(target_os = "macos", target_arch = "aarch64"));
/// The Windows x86-64 target, whose thread observation is `GetCurrentThreadId` (a positive identifier a thread keeps and another thread does not share).
const WINDOWS: bool = cfg!(all(
    target_os = "windows",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
));
const LINUX: bool = cfg!(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    target_pointer_width = "64",
    target_endian = "little"
));

/// **A failing `pthread_threadid_np` is never taken for a thread**: its positive error number is
/// negated, an identifier of zero stays zero and one above `i64::MAX` becomes `i64::MIN` — all three
/// refused by the gate's `raw > 0` rule — and a real identifier passes unchanged.
///
/// **Mutation.** Pass `ret` through unchanged (`ESRCH` would read as thread 3), or saturate a large
/// identifier to `i64::MAX`: this fails.
#[test]
fn the_darwin_thread_encoding_refuses_every_failure() {
    assert_eq!(ffi::darwin_thread_raw(3, 0), -3, "ESRCH");
    assert_eq!(
        ffi::darwin_thread_raw(22, 77),
        -22,
        "EINVAL, whatever the id says"
    );
    assert_eq!(ffi::darwin_thread_raw(0, 0), 0);
    assert_eq!(ffi::darwin_thread_raw(0, u64::MAX), i64::MIN);
    assert_eq!(ffi::darwin_thread_raw(0, 1 << 63), i64::MIN);
    assert_eq!(ffi::darwin_thread_raw(0, 21_020_526), 21_020_526);
    for refused in [
        ffi::darwin_thread_raw(3, 0),
        ffi::darwin_thread_raw(0, 0),
        ffi::darwin_thread_raw(0, u64::MAX),
    ] {
        assert!(refused <= 0, "{refused} would pass the gate");
    }
}

/// **This target's own `RLIM_INFINITY` is unlimited and nothing else is**: Darwin's is `i64::MAX`,
/// Linux's all ones; on Darwin all ones is a finite value it cannot produce.
///
/// **Mutation.** Decode `u64::MAX` as unlimited on Darwin, or `i64::MAX` on Linux: this fails.
#[test]
fn only_this_targets_infinity_is_unlimited() {
    let darwin_infinity = 0x7fff_ffff_ffff_ffff_u64;
    if DARWIN {
        assert_eq!(
            decode_bootstrap_limit(darwin_infinity),
            BootstrapLimit::Unlimited
        );
        assert_eq!(
            decode_bootstrap_limit(u64::MAX),
            BootstrapLimit::Finite(u64::MAX)
        );
    } else {
        assert_eq!(decode_bootstrap_limit(u64::MAX), BootstrapLimit::Unlimited);
        assert_eq!(
            decode_bootstrap_limit(darwin_infinity),
            BootstrapLimit::Finite(darwin_infinity)
        );
    }
    assert_eq!(
        decode_bootstrap_limit(8_372_224),
        BootstrapLimit::Finite(8_372_224)
    );
}

/// **On a supported target the frame observes completely**: every observation answered 0, four
/// on Linux and six on Darwin, and a Ready holds the same frame; a second observe makes no call.
#[test]
fn the_frame_observes_completely_on_a_supported_target() {
    if !(LINUX || DARWIN) {
        return;
    }
    let mut frame = BootstrapObservation::prepare();
    frame.observe().expect("the frame observes");
    let count = if DARWIN { 6 } else { 4 };
    assert_eq!(frame.raw_results(), vec![0; count].as_slice());
    assert_eq!(frame.progress(), (count as u8, count as u8));
    frame
        .observe()
        .expect("a complete frame answers again without entering");
    let ready = frame
        .into_ready()
        .unwrap_or_else(|_| panic!("a complete frame"));
    assert!(ready.total_physical_bytes() > 0);
    assert!(ready.immediate_free_bytes() <= ready.total_physical_bytes());
}

/// **The Darwin readings are the system's**, each against an oracle outside this crate:
/// `sysctl -n hw.memsize` and `hw.pagesize` exactly, `getpagesize()` for the page, `ulimit -v`,
/// `-d` and `-s` (KiB, or `unlimited`) for the limits, and — for the free-page count, which moves
/// with every process — only that it is nonzero and at most the memory in pages.
///
/// **Mutation.** Read `hw.pagesize` into the memory slot, take `RLIMIT_RSS` for data, or decode
/// a limit in KiB: this fails.
#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn the_darwin_readings_are_the_systems() {
    let shell = |command: &str| -> String {
        let output = std::process::Command::new("/bin/sh")
            .args(["-c", command])
            .output()
            .expect("the shell runs");
        String::from_utf8(output.stdout)
            .expect("ascii")
            .trim()
            .to_owned()
    };
    let mut frame = BootstrapObservation::prepare();
    frame.observe().expect("the frame observes");
    let ready = frame
        .into_ready()
        .unwrap_or_else(|_| panic!("a complete frame"));
    let memsize: u64 = shell("sysctl -n hw.memsize").parse().expect("a number");
    let pagesize: u64 = shell("sysctl -n hw.pagesize").parse().expect("a number");
    assert_eq!(ready.total_physical_bytes(), memsize);
    assert_eq!(ready.page_bytes(), pagesize);
    assert_eq!(
        i64::try_from(ready.page_bytes()).expect("small"),
        ffi::darwin_page_size_control(),
        "the free-page unit is the VM page"
    );
    let free = ready.immediate_free_bytes();
    assert!(free > 0 && free <= memsize, "{free} of {memsize}");
    for (reading, flag) in [
        (ready.address_space_limit(), "-v"),
        (ready.data_limit(), "-d"),
        (ready.stack_limit(), "-s"),
    ] {
        let expected = match shell(&format!("ulimit {flag}")).as_str() {
            "unlimited" => BootstrapLimit::Unlimited,
            kib => BootstrapLimit::Finite(kib.parse::<u64>().expect("KiB") * 1024),
        };
        assert_eq!(reading.current, expected, "ulimit {flag}");
    }
}

/// **The Darwin layouts are the SDK's**: `struct rlimit` is two `u64` at 0 and 8, the `sysctl`
/// slots are 8, 8 and 4 bytes, and the resources are `RLIMIT_AS` = 5, `RLIMIT_DATA` = 2,
/// `RLIMIT_STACK` = 3 (the SDK headers, read on the M4 on 2026-10-05).
#[test]
#[cfg(all(feature = "fixture", target_os = "macos", target_arch = "aarch64"))]
fn the_darwin_layouts_are_the_sdks() {
    assert_eq!(
        BootstrapObservation::darwin_layout_control(),
        [16, 8, 0, 8, 8, 8, 4, 5, 2, 3]
    );
}

/// **A refused limit is the first cause and stops everything after it**: the fixture asks the
/// kernel for a resource it refuses, the raw reply is kept negative, the address-space observation
/// is named, and a second observe makes no further call.
///
/// **Mutation.** Continue after a refusal, or let a later observe enter again: this fails.
#[test]
#[cfg(feature = "fixture")]
fn a_refused_limit_is_the_first_cause_and_nothing_follows() {
    if !(LINUX || DARWIN) {
        return;
    }
    let mut frame = BootstrapObservation::prepare();
    assert!(frame.observe_invalid_resource_control().is_err());
    let at: u8 = if DARWIN { 3 } else { 1 };
    match frame.cause() {
        Some(BootstrapCause::Kernel {
            operation: BootstrapOperation::AddressSpace,
            raw,
        }) => assert!(*raw < 0, "{raw}"),
        other => panic!("the refused limit is the first cause: {other:?}"),
    }
    assert_eq!(frame.progress(), (at + 1, at));
    let raw_before = frame.raw_results().to_vec();
    assert!(frame.observe().is_err());
    assert_eq!(frame.progress(), (at + 1, at), "no further entry");
    assert_eq!(frame.raw_results(), raw_before.as_slice());
    assert!(frame.into_ready().is_err());
}

/// **A reading of the wrong size is the first cause and stops everything after it** (the ADR-0035
/// Darwin amendment's acceptance): `hw.memsize` read into a slot twice its width answers its real
/// length, eight bytes; that is an unexpected reply naming the physical-memory reading and the
/// length, no later reading is entered, and a second observe enters nothing.
///
/// **Mutation.** Accept a reply whose length is not the slot's, or let a later observe enter
/// again: this fails.
#[test]
#[cfg(all(feature = "fixture", target_os = "macos", target_arch = "aarch64"))]
fn a_reading_of_the_wrong_size_is_the_first_cause() {
    let mut frame = BootstrapObservation::prepare();
    assert!(frame.observe_wrong_width_control().is_err());
    match frame.cause() {
        Some(BootstrapCause::UnexpectedReply {
            operation: BootstrapOperation::PhysicalMemory,
            raw,
        }) => assert_eq!(
            *raw,
            (1_i64 << 32) + 8,
            "the mismatch carries the answered length"
        ),
        other => panic!("the wrong-width reading is the first cause: {other:?}"),
    }
    assert_eq!(frame.progress(), (1, 0));
    let raw_before = frame.raw_results().to_vec();
    assert!(frame.observe().is_err());
    assert_eq!(frame.progress(), (1, 0), "no further entry");
    assert_eq!(frame.raw_results(), raw_before.as_slice());
    assert!(frame.into_ready().is_err());
}

/// **Every other target refuses before any effect**, as before the Darwin profile.
#[test]
#[cfg(feature = "fixture")]
fn an_unsupported_target_refuses_before_any_effect() {
    let mut frame = BootstrapObservation::unsupported_control();
    assert!(frame.observe().is_err());
    assert_eq!(frame.cause(), Some(&BootstrapCause::UnsupportedPlatform));
    assert_eq!(frame.progress(), (0, 0));
}

/// **The controller thread is observed by the kernel's identifier**: positive on a supported
/// target, the same on the same thread and different on another — the property the source gate
/// compares on every native callback.
///
/// **Mutation.** Deposit a constant, or the process identifier: the two threads agree and this
/// fails.
#[test]
fn the_controller_thread_is_the_kernels_identifier() {
    if !(LINUX || DARWIN || WINDOWS) {
        let mut observation = SourceThreadObservation::prepare();
        assert_eq!(
            observation.observe(),
            Err(SourceGateRefusal::UnsupportedPlatform)
        );
        return;
    }
    let observe = || {
        let mut observation = SourceThreadObservation::prepare();
        observation.observe().expect("observed");
        observation.raw_reply().expect("a reply")
    };
    let here = observe();
    assert!(here > 0);
    assert_eq!(observe(), here, "the same thread");
    let there = std::thread::spawn(observe).join().expect("joined");
    assert!(there > 0);
    assert_ne!(there, here, "another thread");
}

/// **The Linux readings are the system's**, on both Linux architectures, each against an oracle outside the
/// observation: `MemTotal` of `/proc/meminfo` exactly for the memory (the kernel fills `sysinfo` and that
/// line from one counter), the soft limits of `/proc/self/limits` for the address space, the data segment and
/// the stack, and the thread identifier `/proc/thread-self` links to for the controller-thread observation.
///
/// **Mutation.** Enter `sysinfo` or `prlimit64` by another architecture's number, read `RLIMIT_DATA` for the
/// stack (where the two limits differ), or take the process id for the thread (on a non-main test thread): this
/// fails.
#[test]
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    target_pointer_width = "64",
    target_endian = "little"
))]
fn the_linux_readings_are_the_systems() {
    let mut frame = BootstrapObservation::prepare();
    frame.observe().expect("the frame observes");
    let ready = frame
        .into_ready()
        .unwrap_or_else(|_| panic!("a complete frame"));
    let mem_total = || -> u64 {
        std::fs::read_to_string("/proc/meminfo")
            .expect("meminfo")
            .lines()
            .find_map(|line| line.strip_prefix("MemTotal:"))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|word| word.parse::<u64>().ok())
            .expect("MemTotal")
            * 1024
    };
    // Read once before and once after the observation: a balloon resizing the memory between the two reads is
    // the one way the counter moves. (A container whose `/proc/meminfo` is virtualised, as under LXCFS, is not a
    // place this oracle holds.)
    let (before, after) = (mem_total(), mem_total());
    let observed = ready.total_physical_bytes();
    assert!(
        observed == before || observed == after,
        "sysinfo says {observed}, MemTotal says {before} then {after}"
    );
    let limits = std::fs::read_to_string("/proc/self/limits").expect("limits");
    let soft = |name: &str| -> BootstrapLimit {
        let line = limits
            .lines()
            .find(|line| line.starts_with(name))
            .unwrap_or_else(|| panic!("{name}"));
        let word = line[name.len()..].split_whitespace().next().expect("soft");
        if word == "unlimited" {
            BootstrapLimit::Unlimited
        } else {
            BootstrapLimit::Finite(word.parse().expect("bytes"))
        }
    };
    assert_eq!(
        ready.address_space_limit().current,
        soft("Max address space")
    );
    assert_eq!(ready.data_limit().current, soft("Max data size"));
    assert_eq!(ready.stack_limit().current, soft("Max stack size"));

    let mut thread = SourceThreadObservation::prepare();
    thread.observe().expect("the thread observes");
    let link = std::fs::read_link("/proc/thread-self").expect("thread-self");
    let tid: i64 = link
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.parse().ok())
        .expect("a thread id");
    assert_eq!(thread.raw_reply(), Some(tid));
}
