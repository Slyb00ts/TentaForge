// =============================================================================
// File: runtime_overhead.rs (TF-P02-104): what the card holds for a loaded model outside every allocation the ledger names.
//
// The CUDA context, the loaded modules and the captured graphs hold device memory that no `cuMemAlloc` of ours names, so a
// plan that cuts the pool to the last byte of the operator's ceiling is over it after the load (the GB10 at `--vram 85%`
// held 1,059,659,488 bytes more than the plan, and the post-load check refused the start). The figure is a per-architecture
// constant in this table, measured once on the card as the post-load `vram_held` minus the plan's `held` of a target
// served without a drafter; the working set the backend answers includes it, so the host charges it with the rest.
// An architecture not measured yet answers zero: the figure is a measurement, never a guess.
// =============================================================================

/// One mebibyte.
const MIB: u64 = 1 << 20;

/// The compute capabilities with a measured figure: `(major, minor, bytes)`.
const MEASURED: &[(u32, u32, u64)] = &[
    // GB10 (DGX Spark, sm_121a), with every allocation priced as the card holds it (the Q8 matrices counted with the weights,
    // 2026-11-18): the driver's own count of the server's memory (`nvidia-smi --query-compute-apps used_memory`, whole MiB;
    // a unified card has no free-memory figure an allocation's fall can be read from) after the warm-up, less the pool's
    // mapped bytes, against the memory_parts line's parts without this row, Qwen 3.8 27B Q4_K_M at the default ceiling:
    // no drafter 20,987,248,640 held against 21,054,730,240 named, DFlash 2 24,380,440,576 against 24,376,619,008, so the
    // runtime holds nothing the parts do not name (the 1 GiB of 2026-11 was a post-load reading against a plan that priced
    // the weights at the manifest's arena, 610,103,296 bytes under the Q8 matrices' tiles the card holds).
    (12, 1, 0),
    // RTX 3090 (sm_86), Linux, with every allocation priced as the card holds it (the memory contract's C6): the card test
    // `plugin::memory_parts_tests` holds the memory audit's sum of every allocation, map, module and graph to the card's free
    // memory's fall past the context to the byte, the 27B Q4_K_M alone and with DFlash 2 attached, and the modules (89 and
    // 97 loads) fell nothing: the runtime holds nothing the parts do not name.
    (8, 6, 0),
    // RTX 4090 (sm_89, Windows 11), Qwen 3.8 27B Q4_K_M, speculation and drafter off, host tiers 0: the post-load `vram_held` less the
    // plan's `held` at `--vram` 90 % / 85 % / 80 % of the available memory (35 / 26 / 17 slots) was 366,841,856 / 404,074,496 /
    // 323,870,720 bytes (raw `evidence/TF-P02-104/raw/win4090-ws-vs-slots-ceiling{2,3}-20261113`); the figure is the largest, 385.3 MiB,
    // rounded up to 400 MiB.
    (8, 9, 400 * MIB),
];

/// The bytes the card holds for a model's runtime beyond its named allocations (zero where not measured).
pub fn runtime_overhead_bytes(compute_capability: Option<(u32, u32)>) -> u64 {
    let Some((major, minor)) = compute_capability else {
        return 0;
    };
    MEASURED
        .iter()
        .find(|(m, n, _)| (*m, *n) == (major, minor))
        .map_or(0, |(_, _, bytes)| *bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_measured_architecture_answers_its_figure_and_any_other_zero() {
        assert_eq!(runtime_overhead_bytes(Some((12, 1))), 0);
        assert_eq!(runtime_overhead_bytes(Some((8, 6))), 0);
        assert_eq!(runtime_overhead_bytes(Some((8, 9))), 400 * MIB);
        assert_eq!(runtime_overhead_bytes(Some((8, 0))), 0);
        assert_eq!(runtime_overhead_bytes(None), 0);
    }
}
