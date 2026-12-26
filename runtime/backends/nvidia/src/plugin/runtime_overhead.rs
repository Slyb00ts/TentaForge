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

/// **What the driver sets aside on a card with the first kernel a context loads that has a stack**, by architecture:
/// `(major, minor, bytes)`. GB10 (sm_121a), 2026-12-25: 27 MiB with the load of the FP8 product's tensor-map tile (8 B a
/// thread), once a context, in whichever of four orders it was loaded beside the wide tile and the K-quant products, which
/// have no stack and took nothing (`evidence/TF-P02-104/gb10-kernel-stack-27-mib-20261225.md`).
const STACKED: &[(u32, u32, u64)] = &[(12, 1, 27 * MIB)];

/// **The card memory a model's kernels with a stack cost** ([`STACKED`]): the FP8 product's tensor-map tile is the only
/// one, loaded for a file that holds an FP8 matrix (`holds_fp8`). Zero for every other file and architecture.
pub fn kernel_stack_bytes(compute_capability: Option<(u32, u32)>, holds_fp8: bool) -> u64 {
    compute_capability
        .filter(|_| holds_fp8)
        .and_then(|(major, minor)| {
            STACKED
                .iter()
                .find(|(m, n, _)| (*m, *n) == (major, minor))
                .map(|(_, _, bytes)| *bytes)
        })
        .unwrap_or(0)
}

/// **How a card prices the page tables of the host memory a context registers** ([`REGISTRATION_TABLES`]): every
/// registration takes its bytes rounded up to `unit` and `each` more of the card's map of host memory, the context's own
/// mappings take `lead`, and the card holds one `page` of tables for every whole `span` of that map.
#[derive(Clone, Copy, Debug)]
struct RegistrationRule {
    page: u64,
    span: u64,
    unit: u64,
    each: u64,
    lead: u64,
}

/// **The card's page tables for registered host memory, by architecture**: `(major, minor, rule)`, the rule of every
/// registration a context makes with the card (`cuMemHostRegister`, portable, by either road: `Card::alloc_pinned`, the
/// engines' page-locked buffers, the host key/value store's chunks and a streamed cut's sets; `Card::register_host`, the
/// move pool's chunks).
///
/// RTX 3090 (sm_86), Linux, driver 615.78.08, 2026-12-03 (`examples/host_registration.rs`, raw
/// `evidence/TF-P02-104/raw/nvidia-host-registration-20261203/sizes.txt`, `ladder.txt` and `ladder-pieces.txt`): the card's
/// free memory fell by whole 2 MiB pages, 0, 0, 0, 1, 2, 4, 8 and 16 of them for 64, 256 and 512 MiB and 1, 2, 4, 8 and 16
/// GiB registered in a fresh context, the same through `alloc_pinned` in one piece, `register_host` in one piece and in
/// 256 MiB pieces; 5 pages for a model's 5,519,747,584 bytes in 17 pieces and then 0, 0, 0, 1, 2, 4, 8 and 16 more for the
/// same sizes on top of it; every page given back with its registration. Ladders to 24 GiB took their k-th page at the
/// piece that reached k GiB in pieces of 256 MiB and of 1 GiB, at the 4k-th piece in pieces of 255 MiB (k x 1,020 MiB:
/// each piece maps 256 MiB, its bytes rounded up to 2 MiB), and at the 15th, 31st, ... 79th, 94th, ... 318th, 333rd, ...
/// 381st piece in pieces of 64 MiB (one page every 16 pieces, 15 twice: each piece maps 257 to 294 KiB past its bytes, that
/// context 98 to 107 MiB of its own). A served start's context maps more of its own: Bielik 7B served at `--ram 32GiB`
/// (a 19,820,707,840 B store in 75 pieces, a 4 GiB move pool in 16 and 270,051,840 B of buffers in 7) took 23 pages and at
/// `--ram 32668MiB` (a store 104,857,600 B smaller) 22, so its own map with the pieces' parts lies between 210 and 312 MiB
/// (raw `serve-bielik-after.log`, `serve-bielik-ram32668.log`). The rule takes 512 KiB a piece and 224 MiB for the context:
/// never under any of those figures, past them by at most one page. An architecture not measured answers zero.
///
/// **Every card of the process pays for every registration** (a portable registration is mapped into every context): with
/// two RTX 3090s visible and both contexts open (raw `cross.txt`), 1, 4 and 16 GiB registered on either card, by
/// `alloc_pinned` and by `register_host`, took 1, 4 and 16 pages on the card registered on and the same 1, 4 and 16 on the
/// other, and both cards gave them back with the registration. So each card owes the rule over every registration the
/// process makes (every workspace's engine buffers, host store and sets on every card, and each one's move pool), with one
/// lead: a load prices its own pieces beside the bytes the plan's `host-registrations` (role 22) names of the others
/// (`placement::registration_tables`).
const REGISTRATION_TABLES: &[(u32, u32, RegistrationRule)] = &[(
    8,
    6,
    RegistrationRule {
        page: 2 * MIB,
        span: 1024 * MIB,
        unit: 2 * MIB,
        each: 512 * 1024,
        lead: 224 * MIB,
    },
)];

/// **The card bytes the page tables of the host memory registered in `pieces` and `beside` take** ([`REGISTRATION_TABLES`]):
/// the pieces' map (each rounded up to its unit, and its own part), the `beside` bytes the process's other workspaces
/// register (their own pieces' parts are theirs to know, so these map as their bytes) and the context's, one page every
/// whole span of it. Zero where the architecture is not measured or no byte is registered.
pub fn registration_table_bytes(
    compute_capability: Option<(u32, u32)>,
    pieces: impl IntoIterator<Item = u64>,
    beside: u64,
) -> u64 {
    let Some(rule) = compute_capability.and_then(|(major, minor)| {
        REGISTRATION_TABLES
            .iter()
            .find(|(m, n, _)| (*m, *n) == (major, minor))
            .map(|(.., rule)| *rule)
    }) else {
        return 0;
    };
    let mapped = pieces
        .into_iter()
        .filter(|bytes| *bytes > 0)
        .map(|bytes| {
            bytes
                .div_ceil(rule.unit)
                .saturating_mul(rule.unit)
                .saturating_add(rule.each)
        })
        .fold(beside, u64::saturating_add);
    if mapped == 0 {
        return 0;
    }
    mapped.saturating_add(rule.lead) / rule.span * rule.page
}

/// **The most the page tables of every measured architecture grow when `pieces` are registered beside anything else**
/// ([`REGISTRATION_TABLES`]): the pieces' map (each rounded up to its unit, and its own part) crosses at most one span
/// boundary past its whole spans, so one page each whole span and one more. For a price that does not know its card's
/// architecture (a drafter's own registrations); zero where nothing is registered.
pub fn registration_growth_bytes(pieces: impl IntoIterator<Item = u64> + Clone) -> u64 {
    REGISTRATION_TABLES
        .iter()
        .map(|(.., rule)| {
            let mapped = pieces
                .clone()
                .into_iter()
                .filter(|bytes| *bytes > 0)
                .map(|bytes| {
                    bytes
                        .div_ceil(rule.unit)
                        .saturating_mul(rule.unit)
                        .saturating_add(rule.each)
                })
                .fold(0, u64::saturating_add);
            if mapped == 0 {
                0
            } else {
                (mapped / rule.span + 1) * rule.page
            }
        })
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Only a file with an FP8 matrix pays for the stack, on the GB10 alone.**
    #[test]
    fn a_stack_is_paid_for_by_an_fp8_file_alone() {
        assert_eq!(kernel_stack_bytes(Some((12, 1)), true), 27 * MIB);
        assert_eq!(kernel_stack_bytes(Some((12, 1)), false), 0);
        assert_eq!(kernel_stack_bytes(Some((8, 6)), true), 0);
        assert_eq!(kernel_stack_bytes(None, true), 0);
    }

    /// **A registration's growth bound is never under what the rule prices it beside anything else, and over by a page at
    /// most**: a drafter's two 67 MB rotary tables and a 1.5 GiB piece, beside every whole and broken figure of registered
    /// bytes from none to 40 GiB.
    ///
    /// **Mutation.** Drop the bound's one more page: the tables beside a figure just under a span are under-priced.
    #[test]
    fn a_registrations_growth_is_bounded() {
        const GIB: u64 = 1024 * MIB;
        for pieces in [vec![67_117_056_u64, 67_117_056], vec![3 * GIB / 2]] {
            let bound = registration_growth_bytes(pieces.iter().copied());
            for beside in (0..=40 * GIB)
                .step_by((GIB / 8) as usize)
                .chain([GIB - 1, 7 * GIB - MIB])
            {
                let grown = registration_table_bytes(Some((8, 6)), pieces.iter().copied(), beside)
                    - registration_table_bytes(Some((8, 6)), [], beside);
                assert!(
                    grown <= bound,
                    "{pieces:?} beside {beside}: {grown} over {bound}"
                );
                assert!(bound <= grown + 2 * (2 * MIB), "{pieces:?} beside {beside}");
            }
        }
        assert_eq!(registration_growth_bytes([0_u64]), 0);
    }

    /// **The page tables are priced as the card measured them** (`REGISTRATION_TABLES`' figures): every size of the fresh
    /// context in one piece and in 256 MiB pieces, the model's 17 pieces and the sizes on top of them, every step of the
    /// four ladders and the served starts of Bielik 7B and Gemma 4 E2B, never under the measurement and over it by at most
    /// one page (the served starts exactly); zero on an architecture not measured or with nothing registered.
    ///
    /// **Mutation.** Drop the rounding to 2 MiB, a piece's own part or the context's lead: Bielik 7B's 23 pages at `--ram
    /// 32GiB` are under-priced; price a page a started span: 512 MiB is priced a page the card did not take.
    #[test]
    fn the_registration_tables_are_priced_as_the_card_measured_them() {
        const GIB: u64 = 1024 * MIB;
        let pages = |pieces: &[u64]| {
            registration_table_bytes(Some((8, 6)), pieces.iter().copied(), 0) / (2 * MIB)
        };
        let held = |pages_priced: u64, taken: u64, what: &str| {
            assert!(
                pages_priced >= taken && pages_priced <= taken + 1,
                "{what}: {pages_priced} pages priced against {taken} taken"
            );
        };
        let model: Vec<u64> = std::iter::once(1_224_780_288)
            .chain(std::iter::repeat_n(256 * MIB, 16))
            .collect();
        held(pages(&model), 5, "the model's");
        for (bytes, taken) in [
            (64 * MIB, 0),
            (256 * MIB, 0),
            (512 * MIB, 0),
            (GIB, 1),
            (2 * GIB, 2),
            (4 * GIB, 4),
            (8 * GIB, 8),
            (16 * GIB, 16),
        ] {
            held(pages(&[bytes]), taken, "one piece");
            let chunks = vec![256 * MIB; usize::try_from(bytes.div_ceil(256 * MIB)).unwrap()];
            held(pages(&chunks), taken, "256 MiB pieces");
            let on_top: Vec<u64> = model.iter().copied().chain(chunks).collect();
            held(pages(&on_top), 5 + taken, "on top of the model's");
        }
        // the ladders: (piece MiB, the piece count at which each page was taken)
        let ladders: [(u64, Vec<u64>); 4] = [
            (255, (1..=24).map(|k| 4 * k).collect()),
            (256, (1..=24).map(|k| 4 * k).collect()),
            (1024, (1..=24).collect()),
            (
                64,
                vec![
                    15, 31, 47, 63, 79, 94, 110, 126, 142, 158, 174, 190, 206, 222, 238, 254, 270,
                    286, 302, 318, 333, 349, 365, 381,
                ],
            ),
        ];
        for (piece, steps) in ladders {
            let mut taken = 0;
            for count in 1..=*steps.last().unwrap() {
                if steps.contains(&count) {
                    taken += 1;
                }
                let pieces = vec![piece * MIB; usize::try_from(count).unwrap()];
                held(
                    pages(&pieces),
                    taken,
                    &format!("{count} pieces of {piece} MiB"),
                );
            }
        }
        // served starts, each engine's buffers taken as one piece: (store chunks of 255 MiB, the store's last chunk, its
        // spare slot, move pool chunks of 256 MiB, buffers) and the pages the card took
        for (chunks, last, spare, moves, buffers, taken, what) in [
            (
                74,
                34_078_720,
                2_088_960,
                16,
                270_051_840,
                23,
                "Bielik 7B at --ram 32GiB",
            ),
            (
                73,
                196_608_000,
                2_088_960,
                16,
                270_051_840,
                22,
                "Bielik 7B at --ram 32668MiB",
            ),
            (
                16,
                52_428_800,
                2_088_960,
                8,
                270_051_840,
                6,
                "Bielik 7B at --ram 12GiB",
            ),
            (0, 0, 0, 16, 1_224_780_288, 5, "Gemma 4 E2B at --ram 32GiB"),
        ] {
            let pieces: Vec<u64> = std::iter::repeat_n(267_386_880, chunks)
                .chain([last, spare, buffers])
                .chain(std::iter::repeat_n(256 * MIB, moves))
                .collect();
            assert_eq!(pages(&pieces), taken, "{what}");
        }
        assert_eq!(registration_table_bytes(Some((8, 9)), [16 * GIB], 0), 0);
        assert_eq!(registration_table_bytes(None, [16 * GIB], 0), 0);
        assert_eq!(registration_table_bytes(Some((8, 6)), [], 0), 0);
        assert_eq!(registration_table_bytes(Some((8, 6)), [0], 0), 0);
    }

    /// **A card pays for what the rest of the process registers** (raw `cross.txt`, two RTX 3090s in one process): 1, 4 and
    /// 16 GiB registered on the other card took 1, 4 and 16 pages on this one, so those bytes beside this card's own model
    /// (its 5 pages of 17 pieces) are 1, 4 and 16 pages more, with one lead; the bytes beside alone are priced as the card
    /// took them, and nothing is priced on an architecture not measured.
    ///
    /// **Mutation.** Leave the bytes beside out of the map, or take a second lead for them: a figure here fails.
    #[test]
    fn a_card_prices_what_the_rest_of_the_process_registers() {
        const GIB: u64 = 1024 * MIB;
        let model: Vec<u64> = std::iter::once(1_224_780_288)
            .chain(std::iter::repeat_n(256 * MIB, 16))
            .collect();
        for (beside, taken) in [(GIB, 1), (4 * GIB, 4), (16 * GIB, 16)] {
            let own = registration_table_bytes(Some((8, 6)), model.iter().copied(), 0);
            let with = registration_table_bytes(Some((8, 6)), model.iter().copied(), beside);
            assert_eq!(own / (2 * MIB), 5);
            assert_eq!((with - own) / (2 * MIB), taken, "{beside} B beside");
            assert_eq!(
                registration_table_bytes(Some((8, 6)), [], beside) / (2 * MIB),
                taken,
                "{beside} B beside alone"
            );
            assert_eq!(registration_table_bytes(Some((8, 9)), [], beside), 0);
        }
    }

    #[test]
    fn a_measured_architecture_answers_its_figure_and_any_other_zero() {
        assert_eq!(runtime_overhead_bytes(Some((12, 1))), 0);
        assert_eq!(runtime_overhead_bytes(Some((8, 6))), 0);
        assert_eq!(runtime_overhead_bytes(Some((8, 9))), 400 * MIB);
        assert_eq!(runtime_overhead_bytes(Some((8, 0))), 0);
        assert_eq!(runtime_overhead_bytes(None), 0);
    }
}
