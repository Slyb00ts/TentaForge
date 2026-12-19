// =============================================================================
// File: dispatch_floor_device_tests.rs
// Description: Probes of what a dependent dispatch costs on the Apple GPU against a software grid barrier inside one
// dispatch, how many threadgroups are resident at once, and what a command buffer's boundary costs (TF-P02-140,
// diagnostics, never a gate).
// =============================================================================

//! **The dispatch floor's probes** (TF-P02-140, `evidence/TF-P02-140/apple-qwen4-dispatch-floor-20261219.md`): every
//! test here is a timing or a residency count, `#[ignore]`d, run by hand on the card. None is a gate.
//!
//! - [`a_dependent_dispatch_against_a_grid_barrier`]: K phases of one small elementwise step, each phase reading what
//!   another threadgroup wrote in the phase before, run as K dependent dispatches (a barrier between each), as K
//!   dispatches on a serial encoder, as K dispatches with no barrier (racing, a bound only), as one dispatch whose threadgroups meet at a software grid
//!   barrier, as that dispatch with its barrier off (racing, the work's own floor), and as K command buffers. Each
//!   ordered road's rows are checked against the host's.
//! - [`resident_threadgroups`]: the largest grid whose threadgroups all reach a bounded meeting point, alone and beside
//!   a dispatch that holds cores, with a grid far past any residency as the negative control.

use std::time::Instant;

use crate::device::{
    BatchSet, MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline,
};
use crate::device_tests::{Opened, filled, open, unchecked};
use crate::error::MetalError;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct Phase {
    uint n;
    uint shift;
};

// One phase: out[i] = in[(i + shift) % n] * 0.999 + 1, so an element reads what another threadgroup wrote.
kernel void floor_phase(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                        constant Phase &p [[buffer(2)]], uint gid [[thread_position_in_grid]],
                        uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < p.n; i += grid) {
        uint j = i + p.shift;
        if (j >= p.n) { j -= p.n; }
        out[i] = in[j] * 0.999f + 1.0f;
    }
}

struct Persistent {
    uint n;
    uint shift;
    uint phases;
    uint groups;
    uint limit;
    uint barrier;
};

// The same phases in one dispatch: after each, every threadgroup meets the others at a software grid barrier (a
// monotonic arrival count, device-scope fences either side), its wait bounded by `limit` polls; a wait that runs out
// counts a timeout in `meet[1]` and goes on (its rows are then wrong, and the host says so).
kernel void floor_persistent(device float *a [[buffer(0)]], device float *b [[buffer(1)]],
                             device atomic_uint *meet [[buffer(2)]], constant Persistent &p [[buffer(3)]],
                             uint tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
                             uint tpt [[threads_per_threadgroup]]) {
    const uint grid = p.groups * tpt;
    const uint gid = tg * tpt + lid;
    for (uint k = 0; k < p.phases; ++k) {
        device const float *in = (k & 1u) ? b : a;
        device float *out = (k & 1u) ? a : b;
        for (uint i = gid; i < p.n; i += grid) {
            uint j = i + p.shift;
            if (j >= p.n) { j -= p.n; }
            out[i] = in[j] * 0.999f + 1.0f;
        }
        if (p.barrier != 0u) {
            threadgroup_barrier(mem_flags::mem_device);
            if (lid == 0u) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                atomic_fetch_add_explicit(&meet[0], 1u, memory_order_relaxed);
                const uint target = p.groups * (k + 1u);
                uint polls = 0u;
                while (atomic_load_explicit(&meet[0], memory_order_relaxed) < target) {
                    if (++polls > p.limit) {
                        atomic_fetch_add_explicit(&meet[1], 1u, memory_order_relaxed);
                        break;
                    }
                }
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
    }
}

struct Meet {
    uint groups;
    uint limit;
};

// Residency: every threadgroup arrives once and waits, bounded, for all the others, all its threads held; `meet[1]` counts the waits that
// ran out, `meet[2]` the largest arrival count any waiter saw.
kernel void floor_resident(device atomic_uint *meet [[buffer(0)]], constant Meet &p [[buffer(1)]],
                           uint lid [[thread_index_in_threadgroup]]) {
    if (lid == 0u) {
        atomic_fetch_add_explicit(&meet[0], 1u, memory_order_relaxed);
        uint polls = 0u;
        uint seen = 0u;
        while ((seen = atomic_load_explicit(&meet[0], memory_order_relaxed)) < p.groups) {
            if (++polls > p.limit) {
                atomic_fetch_add_explicit(&meet[1], 1u, memory_order_relaxed);
                break;
            }
        }
        atomic_fetch_max_explicit(&meet[2], seen, memory_order_relaxed);
    }
    // every thread stays until its threadgroup's waiter is done, so a threadgroup holds all its threads
    threadgroup_barrier(mem_flags::mem_none);
}

// A dispatch that holds its cores: each threadgroup's first thread polls a word nobody writes `limit` times, the
// others waiting for it.
kernel void floor_hold(device atomic_uint *word [[buffer(0)]], constant uint &limit [[buffer(1)]],
                       uint lid [[thread_index_in_threadgroup]]) {
    if (lid == 0u) {
        uint sum = 0u;
        for (uint i = 0u; i < limit; ++i) {
            sum += atomic_load_explicit(&word[1], memory_order_relaxed);
        }
        if (sum == 0xffffffffu) { atomic_store_explicit(&word[0], sum, memory_order_relaxed); }
    }
    threadgroup_barrier(mem_flags::mem_none);
}
"#;

const THREADS: usize = 256;

struct Probes {
    phase: MetalPipeline,
    persistent: MetalPipeline,
    resident: MetalPipeline,
    hold: MetalPipeline,
}

fn probes(device: &MetalDevice) -> Probes {
    let library = device.compile(SOURCE).expect("the probes compile");
    let pipeline = |name| device.pipeline(&library, name).expect("a probe pipeline");
    Probes {
        phase: pipeline("floor_phase"),
        persistent: pipeline("floor_persistent"),
        resident: pipeline("floor_resident"),
        hold: pipeline("floor_hold"),
    }
}

fn words(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn floats(buffer: &MetalBuffer) -> Vec<f32> {
    buffer
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn counts(buffer: &MetalBuffer) -> Vec<u32> {
    buffer
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

/// The host's rows after `phases` phases from `start`.
fn host_phases(start: &[f32], shift: usize, phases: usize) -> Vec<f32> {
    let n = start.len();
    let mut rows = start.to_vec();
    for _ in 0..phases {
        rows = (0..n)
            .map(|i| rows[(i + shift) % n] * 0.999 + 1.0)
            .collect();
    }
    rows
}

/// Whether `rows` are the host's, bit for bit (the device's multiply and add are IEEE; fast math is off).
fn agrees(rows: &[f32], host: &[f32]) -> bool {
    rows.iter()
        .zip(host)
        .all(|(a, b)| a.to_bits() == b.to_bits())
}

/// One phase's dispatch: slot `from` read, slot `to` written.
fn phase_step<'s>(
    pipeline: &'s MetalPipeline,
    from: usize,
    to: usize,
    inline: Vec<u8>,
    groups: usize,
) -> impl for<'c> FnOnce(BatchSet<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's {
    move |set| {
        let ([input], [output]) = set.slots([from], [to])?;
        Ok(unchecked(
            pipeline,
            vec![
                MetalBinding::Read(input),
                MetalBinding::Write(output),
                MetalBinding::Inline(inline),
            ],
            [groups, 1, 1],
            [THREADS, 1, 1],
        ))
    }
}

/// How one road runs the phases.
#[derive(Clone, Copy, Debug)]
enum Road {
    /// K dispatches, a barrier between each.
    Dependent,
    /// K dispatches on a serial encoder (each after the one before, no barrier encoded).
    Serial,
    /// K dispatches, no barrier (racing: a bound only).
    Unordered,
    /// K command buffers, one dispatch each (each also printed as its busy spans and the host's wall).
    Buffers,
    /// One dispatch, a software grid barrier between phases.
    GridBarrier,
    /// One dispatch, no barrier (racing: the work's own floor).
    NoBarrier,
}

/// Runs `phases` phases of `n` floats over `groups` threadgroups on `road`: answers the device's seconds (from the first
/// command buffer's start to the last one's end), whether the rows are the host's, and the grid barrier's timeouts.
fn run_road(
    device: &MetalDevice,
    probes: &Probes,
    road: Road,
    groups: usize,
    n: usize,
    phases: usize,
) -> (f64, bool, u32) {
    let shift = 257 % n.max(1);
    let start: Vec<f32> = (0..n).map(|i| (i % 97) as f32 * 0.25).collect();
    let bytes: Vec<u8> = start.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut set = vec![
        filled(device, &bytes),
        filled(device, &vec![0; n * 4]),
        filled(device, &[0; 16]),
    ];
    let phase = words(&[n as u32, shift as u32]);
    let (seconds, timeouts) = match road {
        Road::Dependent | Road::Serial | Road::Unordered | Road::Buffers => {
            let started = Instant::now();
            let concurrent = !matches!(road, Road::Serial);
            let mut batch = device.batch_with(&mut set, concurrent).expect("a batch");
            for k in 0..phases {
                let (from, to) = if k % 2 == 0 { (0, 1) } else { (1, 0) };
                let build = phase_step(&probes.phase, from, to, phase.clone(), groups);
                if matches!(road, Road::Unordered) && k > 0 {
                    batch.encode_unordered(build).expect("encode");
                } else {
                    batch.encode(build).expect("encode");
                }
                if matches!(road, Road::Buffers) && k + 1 < phases {
                    batch.flush().expect("a commit");
                }
            }
            let (report, spans) = batch.finish_spans().expect("ran");
            if matches!(road, Road::Buffers) {
                eprintln!(
                    "  buffers: device span {:.2} us a phase, busy {:.2}, host wall {:.2}",
                    report.gpu_seconds / phases as f64 * 1e6,
                    spans.iter().sum::<f64>() / phases as f64 * 1e6,
                    started.elapsed().as_secs_f64() / phases as f64 * 1e6
                );
            }
            (report.gpu_seconds, 0)
        }
        Road::GridBarrier | Road::NoBarrier => {
            let barrier = u32::from(matches!(road, Road::GridBarrier));
            let inline = words(&[
                n as u32,
                shift as u32,
                phases as u32,
                groups as u32,
                1 << 22,
                barrier,
            ]);
            let pipeline = &probes.persistent;
            let mut batch = device.batch_with(&mut set, true).expect("a batch");
            batch
                .encode(move |set| {
                    let ([], [a, b, meet]) = set.slots([], [0, 1, 2])?;
                    Ok(unchecked(
                        pipeline,
                        vec![
                            MetalBinding::Write(a),
                            MetalBinding::Write(b),
                            MetalBinding::Write(meet),
                            MetalBinding::Inline(inline),
                        ],
                        [groups, 1, 1],
                        [THREADS, 1, 1],
                    ))
                })
                .expect("encode");
            let seconds = batch.finish().expect("ran").gpu_seconds;
            (seconds, counts(&set[2])[1])
        }
    };
    let rows = floats(&set[phases % 2]);
    let host = host_phases(&start, shift, phases);
    (seconds, agrees(&rows, &host), timeouts)
}

/// **A dependent dispatch against a software grid barrier** (diagnostic, never a gate): µs a phase on each road, at a
/// phase of one float a thread (4,096 phases, long enough for the clock to rise) and of 2.5 MiB read and written (512
/// phases), over 1 to 160 threadgroups of 256 threads. Each figure is the median of seven runs after a warm-up run, the
/// least beside it; the ordered roads' rows are checked against the host's.
#[test]
#[ignore = "a timing on the Apple GPU, not a check"]
fn a_dependent_dispatch_against_a_grid_barrier() {
    let Opened { device, .. } = &open().expect("the device opens");
    let probes = probes(device);
    for (groups, per_thread, phases) in [
        (1, 1, 4_096),
        (8, 1, 4_096),
        (40, 1, 4_096),
        (80, 1, 4_096),
        (132, 1, 4_096),
        (160, 1, 4_096),
        (40, 64, 512),
        (80, 32, 512),
        (160, 16, 512),
    ] {
        let n = groups * THREADS * per_thread;
        for road in [
            Road::Dependent,
            Road::Serial,
            Road::Unordered,
            Road::Buffers,
            Road::GridBarrier,
            Road::NoBarrier,
        ] {
            let _ = run_road(device, &probes, road, groups, n, phases);
            let mut seconds = Vec::new();
            let mut right = true;
            let mut timeouts = 0;
            for _ in 0..7 {
                let (s, ok, t) = run_road(device, &probes, road, groups, n, phases);
                seconds.push(s);
                right &= ok;
                timeouts += t;
            }
            seconds.sort_by(f64::total_cmp);
            let checked = match road {
                Road::Unordered | Road::NoBarrier => "racing",
                _ if right => "rows=host",
                _ => "rows DIFFER",
            };
            eprintln!(
                "groups={groups} n={n} phases={phases} road={road:?}: {:.2} us a phase (min {:.2}), {checked}, timeouts={timeouts}",
                seconds[3] / phases as f64 * 1e6,
                seconds[0] / phases as f64 * 1e6,
            );
        }
    }
}

/// The residency trial's dispatch over slot 0.
fn meet_step<'s>(
    pipeline: &'s MetalPipeline,
    inline: Vec<u8>,
    groups: usize,
    threads: usize,
) -> impl for<'c> FnOnce(BatchSet<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's {
    move |set| {
        let ([], [meet]) = set.slots([], [0])?;
        Ok(unchecked(
            pipeline,
            vec![MetalBinding::Write(meet), MetalBinding::Inline(inline)],
            [groups, 1, 1],
            [threads, 1, 1],
        ))
    }
}

/// One residency trial of `groups` threadgroups of `threads`, beside `held` threadgroups of [`floor_hold`] when
/// non-zero: the timeouts and the largest arrival count a waiter saw.
fn meet(
    device: &MetalDevice,
    probes: &Probes,
    groups: usize,
    threads: usize,
    held: usize,
) -> (u32, u32) {
    let mut set = vec![filled(device, &[0; 16]), filled(device, &[0; 8])];
    let mut batch = device.batch_with(&mut set, true).expect("a batch");
    if held > 0 {
        let pipeline = &probes.hold;
        batch
            .encode(move |set| {
                let ([], [word]) = set.slots([], [1])?;
                Ok(unchecked(
                    pipeline,
                    vec![
                        MetalBinding::Write(word),
                        MetalBinding::Inline(words(&[1 << 20])),
                    ],
                    [held, 1, 1],
                    [1_024, 1, 1],
                ))
            })
            .expect("encode");
    }
    let inline = words(&[groups as u32, 1 << 20]);
    let build = meet_step(&probes.resident, inline, groups, threads);
    if held > 0 {
        batch.encode_unordered(build).expect("encode");
    } else {
        batch.encode(build).expect("encode");
    }
    batch.finish().expect("ran");
    let words = counts(&set[0]);
    (words[1], words[2])
}

/// **Resident threadgroups** (diagnostic, never a gate): the largest grid whose threadgroups all meet, at 256 and
/// 1,024 threads a threadgroup, five trials a size; then beside a dispatch of 40 threadgroups of 1,024 threads that
/// holds its cores; and a grid of 16,384 threadgroups that cannot all be resident, which must time out (the negative
/// control: a meeting that never times out proves nothing).
#[test]
#[ignore = "a residency count on the Apple GPU, not a check"]
fn resident_threadgroups() {
    let Opened { device, .. } = &open().expect("the device opens");
    let probes = probes(device);
    for (threads, held) in [(256, 0), (1_024, 0), (256, 40)] {
        let mut largest = 0;
        for groups in [
            40, 80, 120, 160, 200, 240, 280, 320, 400, 480, 560, 640, 800, 960, 1_280, 1_600,
        ] {
            let trials: Vec<(u32, u32)> = (0..5)
                .map(|_| meet(device, &probes, groups, threads, held))
                .collect();
            let failed = trials.iter().filter(|(t, _)| *t > 0).count();
            let seen = trials.iter().map(|(_, s)| *s).min().unwrap_or(0);
            eprintln!(
                "threads={threads} held={held} groups={groups}: {failed} of 5 trials timed out, the least largest arrival {seen}"
            );
            if failed == 0 {
                largest = groups;
            } else {
                break;
            }
        }
        eprintln!("threads={threads} held={held}: every trial met up to {largest} threadgroups");
    }
    let (timeouts, seen) = meet(device, &probes, 16_384, 256, 0);
    eprintln!(
        "negative control, 16,384 threadgroups: {timeouts} waits timed out, the largest arrival {seen}"
    );
    assert!(
        timeouts > 0,
        "a grid past any residency met: the bounded wait does not prove residency"
    );
}
