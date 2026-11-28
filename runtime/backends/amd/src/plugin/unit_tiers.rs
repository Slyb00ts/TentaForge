// =============================================================================
// File: unit_tiers.rs
// Description: ABI 47's unit words on AMD (group 19's plan_unit_tiers, set_unit_homes, get_unit_tiers; ADR-0068 §4 and §13.2, TF-P02-138 F3d): the AMD backend's one rule of what a routed-stream model places by unit (an expert unit in mxfp4-unit-r16, a Q4_0 table row, a BF16 embedding row), the plan of a manifest, the admission of a load's homes and the ledger they answer.
// Example: let plan = unit_plan(&shape, &manifest, profile.len())?;
// =============================================================================

//! **The rule.** A model places weights by unit only when its shape carries the routed block and the
//! residual-stream block (profile `qwen4-exp`, ADR-0068 §4.1). Its classes, the one reading every unit
//! word and the ledger share:
//!
//! - an **expert unit**: one routed expert's gate, up and down planes in the resident layout
//!   `mxfp4-unit-r16`, padded to whole 4 KiB pages (`StreamUnitLayout`, the codec's one definition:
//!   2,613,248 bytes for Flash-Next), one a routed expert of every routed layer and of the drafter's
//!   layers (25,088 for Flash-Next; the shared experts are part of the dense share, split by rows);
//! - a **table row**: one `Q4_0` row of the n-gram table, 18 bytes a block of 32;
//! - an **embedding row**: one BF16 row of the embedding.
//!
//! **What never moves** (`fixed_bytes`) is the manifest's weights less its expert units and its
//! embedding: the dense share, the shared experts, the head. The table is in the model's regions,
//! never in the weights.
//!
//! **Homes on AMD** are ADR-0068 §3's: rank `r` of `N` owns expert `e` when `e mod N = r`; a card
//! home lives on its owner's card, a host home in registered user pages
//! ([`crate::memory::MemoryKind::UserPages`], [`crate::misses::HostHomes`]), a disk home in the
//! load's spill file. The engine that serves them is the class-5 engine, a later slice; until it
//! lands no AMD load of a stream shape begins (`placement::admit_shape`), so no sealed AMD model
//! places anything by unit and the ledger of every seat is zero, which `admit_unit_tiers` admits.

use super::error::{AmdPluginRefusal, AmdPluginResult};
use tenta_device::plugin::repr::{
    ModelShapeRepr, UNIT_CLASS_EMBEDDING_ROW, UNIT_CLASS_EXPERT, UNIT_CLASS_TABLE_ROW,
    UNIT_CLASSES, UnitClassRepr, UnitHomesRepr, UnitTierBytesRepr, UnitTierLedgerRepr,
    UnitTierPlanRepr,
};
use tenta_execution_artifact::{EXPERT_UNITS_ROLE, ExecutionManifest, StreamUnitLayout};

/// Bytes of one `Q4_0` block of 32 elements: a half scale and sixteen code bytes.
const TABLE_BLOCK_BYTES: u64 = 18;
/// The embedding's source, by the name every routed-stream manifest gives it.
const EMBEDDING_TENSOR: &str = "embed_tokens.weight";

fn refused(why: &str) -> AmdPluginRefusal {
    AmdPluginRefusal::WeightTiers(format!("unit tiers: {why}"))
}

/// **What a model of `shape` places by unit on AMD**, or `None` for a shape that places nothing by
/// unit (no routed block, no stream block, or widths the unit layout does not take).
#[must_use]
pub fn unit_classes(shape: &ModelShapeRepr) -> Option<[UnitClassRepr; UNIT_CLASSES]> {
    if shape.moe.moe_present != 1 || shape.stream.stream_present != 1 {
        return None;
    }
    let layout = StreamUnitLayout::of(shape.hidden, shape.moe.expert_width)?;
    let experts = shape.moe.expert_count.checked_mul(
        shape
            .moe
            .moe_layers
            .checked_add(shape.stream.draft_layers)?,
    )?;
    if experts == 0
        || shape.stream.table_rows == 0
        || !shape.stream.table_width.is_multiple_of(32)
        || shape.vocabulary == 0
    {
        return None;
    }
    let mut classes = [UnitClassRepr::default(); UNIT_CLASSES];
    classes[UNIT_CLASS_EXPERT] = UnitClassRepr {
        unit_bytes: u64::from(layout.unit_bytes),
        units: experts,
    };
    classes[UNIT_CLASS_TABLE_ROW] = UnitClassRepr {
        unit_bytes: (shape.stream.table_width / 32).checked_mul(TABLE_BLOCK_BYTES)?,
        units: shape.stream.table_rows,
    };
    classes[UNIT_CLASS_EMBEDDING_ROW] = UnitClassRepr {
        unit_bytes: shape.hidden.checked_mul(2)?,
        units: shape.vocabulary,
    };
    classes
        .iter()
        .all(|class| class.units.checked_mul(class.unit_bytes).is_some())
        .then_some(classes)
}

/// **One tensor of a manifest, as the plan reads it**: its role, its name and its resident length.
pub struct ManifestWeight<'a> {
    pub role: u32,
    pub name: &'a str,
    pub length: u64,
}

/// **The plan of a model of `shape` whose weights are `tensors`**, for a routing profile of
/// `profile` counts (zero for none): the classes, what never moves, the counts read.
///
/// # Errors
///
/// A shape that places nothing by unit; a profile that is neither absent nor one count an expert
/// unit; expert-unit tensors that are not every expert unit of the shape at its unit bytes; no
/// embedding; weights smaller than the units they hold.
pub fn plan_of<'a>(
    shape: &ModelShapeRepr,
    tensors: impl IntoIterator<Item = ManifestWeight<'a>>,
    profile: usize,
) -> AmdPluginResult<UnitTierPlanRepr> {
    let classes = unit_classes(shape)
        .ok_or_else(|| refused("this model's shape places nothing by unit on the AMD backend"))?;
    let experts = classes[UNIT_CLASS_EXPERT];
    if profile != 0 && profile as u64 != experts.units {
        return Err(refused(&format!(
            "a routing profile of {profile} counts for a model of {} expert units",
            experts.units
        )));
    }
    let (mut total, mut units, mut embedding) = (0u64, 0u64, None);
    for tensor in tensors {
        total = total
            .checked_add(tensor.length)
            .ok_or_else(|| refused("the manifest's weights overflow"))?;
        if tensor.role == EXPERT_UNITS_ROLE {
            units = units
                .checked_add(tensor.length)
                .ok_or_else(|| refused("the manifest's expert units overflow"))?;
        }
        if tensor.name == EMBEDDING_TENSOR {
            embedding = Some(tensor.length);
        }
    }
    let expected = experts.units * experts.unit_bytes;
    if units != expected {
        return Err(refused(&format!(
            "the manifest's expert units hold {units} bytes, not the shape's {} units of {} bytes",
            experts.units, experts.unit_bytes
        )));
    }
    let embedding = embedding.ok_or_else(|| refused("the manifest names no embedding"))?;
    let fixed = total
        .checked_sub(units)
        .and_then(|left| left.checked_sub(embedding))
        .ok_or_else(|| refused("the manifest's weights are smaller than the units they hold"))?;
    Ok(UnitTierPlanRepr {
        struct_size: std::mem::size_of::<UnitTierPlanRepr>(),
        classes,
        fixed_bytes: fixed,
        profile_counts: profile as u64,
    })
}

/// **[`plan_of`] over a manifest's bytes**, decoded and held to the artifact's address first.
///
/// # Errors
///
/// A manifest that does not decode, whose address is not `artifact_hash`, or whose schedule class is
/// not the routed-stream profile's; then [`plan_of`]'s refusals.
pub fn plan_of_manifest(
    shape: &ModelShapeRepr,
    manifest_bytes: &[u8],
    artifact_hash: tenta_device::plugin::repr::ContentHashRepr,
    profile: usize,
) -> AmdPluginResult<UnitTierPlanRepr> {
    // A shape that places nothing by unit is refused before the manifest is read.
    unit_classes(shape)
        .ok_or_else(|| refused("this model's shape places nothing by unit on the AMD backend"))?;
    let manifest = ExecutionManifest::decode(manifest_bytes)
        .map_err(|error| refused(&format!("the manifest: {error}")))?;
    let address = manifest
        .content_address()
        .map_err(|error| refused(&format!("the manifest: {error}")))?;
    if tenta_device::plugin::repr::ContentHashRepr::of(&address)
        .map_err(|_| AmdPluginRefusal::ArtifactHashMismatch)?
        != artifact_hash
    {
        return Err(AmdPluginRefusal::ArtifactHashMismatch);
    }
    if manifest.schedule_class != tenta_device::plugin::repr::stream_profile::SCHEDULE_CLASS {
        return Err(refused(
            "the manifest is not a routed-stream (schedule class 5) model's",
        ));
    }
    plan_of(
        shape,
        manifest.tensors.iter().map(|tensor| ManifestWeight {
            role: tensor.role,
            name: &tensor.name,
            length: tensor.length,
        }),
        profile,
    )
}

/// **Admits a load's homes** against the model's classes and the disk tier its load was given
/// (`disk_ceiling`, zero without one): every class's homes add up to its units, and what they put on
/// disk fits the tier. A refusal has no effect: the homes stay open.
///
/// # Errors
///
/// A shape that places nothing by unit, homes that do not add up, or more on disk than the tier.
pub fn admit_homes(
    shape: &ModelShapeRepr,
    homes: &UnitHomesRepr,
    disk_ceiling: u64,
) -> AmdPluginResult<()> {
    let classes = unit_classes(shape)
        .ok_or_else(|| refused("this load places nothing by unit: no homes are set on it"))?;
    let mut disk = 0u64;
    for (class, counts) in classes.iter().zip(&homes.classes) {
        if counts.total() != Some(class.units) {
            return Err(refused(&format!(
                "homes of {:?} for a class of {} units",
                counts, class.units
            )));
        }
        disk = counts
            .disk
            .checked_mul(class.unit_bytes)
            .and_then(|bytes| bytes.checked_add(disk))
            .ok_or_else(|| refused("the disk homes overflow"))?;
    }
    if disk > disk_ceiling {
        return Err(refused(&format!(
            "the homes put {disk} bytes on disk and the load's disk tier holds {disk_ceiling}"
        )));
    }
    Ok(())
}

/// **The ledger of a model** (ADR-0068 §4.7): for a model of `shape` whose load set `homes`, each
/// class's homes at its unit bytes, the card pool's slots at an expert unit's bytes, the host cache's
/// at a table row's; for a model whose load set none (`None`), or whose shape places nothing by unit,
/// nothing at all. The counters stay zero until an engine serves the homes.
#[must_use]
pub fn ledger_of(homed: Option<(&ModelShapeRepr, &UnitHomesRepr)>) -> UnitTierLedgerRepr {
    let mut ledger = UnitTierLedgerRepr {
        struct_size: std::mem::size_of::<UnitTierLedgerRepr>(),
        ..UnitTierLedgerRepr::UNWRITTEN
    };
    let Some((Some(classes), homes)) = homed.map(|(shape, homes)| (unit_classes(shape), homes))
    else {
        return ledger;
    };
    for ((bytes, class), counts) in ledger.classes.iter_mut().zip(&classes).zip(&homes.classes) {
        *bytes = UnitTierBytesRepr {
            card_bytes: counts.card.saturating_mul(class.unit_bytes),
            host_bytes: counts.host.saturating_mul(class.unit_bytes),
            disk_bytes: counts.disk.saturating_mul(class.unit_bytes),
        };
    }
    ledger.card_pool_bytes = homes
        .card_pool_slots
        .saturating_mul(classes[UNIT_CLASS_EXPERT].unit_bytes);
    ledger.host_cache_bytes = homes
        .host_cache_slots
        .saturating_mul(classes[UNIT_CLASS_TABLE_ROW].unit_bytes);
    ledger
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_device::plugin::repr::{
        ContentHashRepr, MoeShapeRepr, StreamShapeRepr, UnitHomeCountsRepr, admit_unit_tiers,
    };

    /// Qwen3.8-Flash-Next's shape, as far as the unit rule reads it.
    fn flash_next() -> ModelShapeRepr {
        let mut shape = tenta_device::plugin::conformance::conformance_shape();
        shape.hidden = 2560;
        shape.vocabulary = 248_320;
        shape.moe = MoeShapeRepr {
            moe_present: 1,
            expert_count: 512,
            top_k: 10,
            expert_width: 640,
            shared_experts: 1,
            shared_width: 640,
            moe_layers: 48,
            shared_gate: 1,
        };
        shape.stream = StreamShapeRepr {
            stream_present: 1,
            branches: 4,
            branch_rank: 320,
            index_heads: 4,
            index_kv_heads: 1,
            index_head_dim: 128,
            index_budget: 2048,
            index_block: 4,
            table_layer: 1,
            table_rows: 320_001_536,
            table_width: 160,
            table_heads: 16,
            table_conv_kernel: 4,
            table_conv_dilation: 3,
            draft_layers: 1,
            reserved: 0,
        };
        shape
    }

    /// **Flash-Next's classes are ADR-0068 §4.1's figures**: 25,088 expert units of 2,613,248
    /// bytes, 320,001,536 table rows of 90 bytes, 248,320 embedding rows of 5,120; a shape with no
    /// stream block, no routed block or widths the layout refuses places nothing by unit.
    ///
    /// **Mutation.** Count the shared experts as units, forget the drafter's layer, or read the
    /// table as BF16: a row fails.
    #[test]
    fn flash_next_places_its_experts_table_and_embedding_by_unit() {
        let classes = unit_classes(&flash_next()).expect("classes");
        assert_eq!(
            classes[UNIT_CLASS_EXPERT],
            UnitClassRepr {
                unit_bytes: 2_613_248,
                units: 25_088
            }
        );
        assert_eq!(
            classes[UNIT_CLASS_TABLE_ROW],
            UnitClassRepr {
                unit_bytes: 90,
                units: 320_001_536
            }
        );
        assert_eq!(
            classes[UNIT_CLASS_EMBEDDING_ROW],
            UnitClassRepr {
                unit_bytes: 5120,
                units: 248_320
            }
        );
        assert_eq!(
            classes[UNIT_CLASS_EXPERT].unit_bytes,
            tenta_w4a8::unit_bytes(2560, 640).expect("a unit") as u64,
            "the codec's layout and the CPU product's are one unit"
        );
        let mut no_stream = flash_next();
        no_stream.stream = StreamShapeRepr::NONE;
        assert_eq!(unit_classes(&no_stream), None);
        let mut no_moe = flash_next();
        no_moe.moe = MoeShapeRepr::NONE;
        assert_eq!(unit_classes(&no_moe), None);
        let mut odd = flash_next();
        odd.moe.expert_width = 650;
        assert_eq!(unit_classes(&odd), None);
        assert_eq!(
            unit_classes(&tenta_device::plugin::conformance::conformance_shape()),
            None
        );
    }

    fn tensors(units: u64) -> Vec<(u32, &'static str, u64)> {
        vec![
            (EXPERT_UNITS_ROLE, "layers.0.mlp.expert_units", units / 2),
            (
                EXPERT_UNITS_ROLE,
                "layers.1.mlp.expert_units",
                units - units / 2,
            ),
            (70, "layers.0.mlp.shared_expert_unit", 2_613_248),
            (1, EMBEDDING_TENSOR, 248_320 * 5120),
            (2, "lm_head.weight", 1000),
        ]
    }

    fn plan(
        shape: &ModelShapeRepr,
        list: &[(u32, &str, u64)],
        profile: usize,
    ) -> AmdPluginResult<UnitTierPlanRepr> {
        plan_of(
            shape,
            list.iter().map(|(role, name, length)| ManifestWeight {
                role: *role,
                name,
                length: *length,
            }),
            profile,
        )
    }

    /// **The plan is the classes, the weights less the units and the embedding, and the profile's
    /// count**, admitted by the host's own rule; a manifest whose units are not the shape's, with no
    /// embedding, or a profile of the wrong length is refused.
    ///
    /// **Mutation.** Leave the embedding in the fixed bytes, accept a profile of any length, or skip
    /// the unit-bytes check: a row fails.
    #[test]
    fn the_plan_reads_the_manifests_units_and_what_never_moves() {
        let shape = flash_next();
        let units = 25_088 * 2_613_248u64;
        let answered = plan(&shape, &tensors(units), 0).expect("a plan");
        assert_eq!(answered.fixed_bytes, 2_613_248 + 1000);
        assert_eq!(answered.profile_counts, 0);
        answered.admit(0).expect("the host admits it");
        let profiled = plan(&shape, &tensors(units), 25_088).expect("a profiled plan");
        profiled.admit(25_088).expect("the host admits it");
        assert!(plan(&shape, &tensors(units), 25_087).is_err());
        assert!(plan(&shape, &tensors(units - 4096), 0).is_err());
        let no_embedding: Vec<_> = tensors(units)
            .into_iter()
            .filter(|(_, name, _)| *name != EMBEDDING_TENSOR)
            .collect();
        assert!(plan(&shape, &no_embedding, 0).is_err());
        assert!(
            plan(
                &tenta_device::plugin::conformance::conformance_shape(),
                &tensors(units),
                0
            )
            .is_err()
        );
        // The conformance unit shape's experts are 32 wide: the layout takes them, and its plan
        // answers or refuses by the manifest, never anything else.
        let conformance = tenta_device::plugin::conformance::conformance_unit_shape();
        assert!(unit_classes(&conformance).is_some() || !conformance.hidden.is_multiple_of(32));
        assert!(
            plan_of_manifest(
                &conformance,
                b"plugin-conformance-manifest",
                ContentHashRepr::ZERO,
                0
            )
            .is_err(),
            "the conformance manifest is not one: refused INVALID"
        );
    }

    fn homes(
        expert: (u64, u64, u64),
        table: (u64, u64, u64),
        embedding: (u64, u64, u64),
    ) -> UnitHomesRepr {
        let counts = |(card, host, disk)| UnitHomeCountsRepr { card, host, disk };
        UnitHomesRepr {
            struct_size: std::mem::size_of::<UnitHomesRepr>(),
            classes: [counts(expert), counts(table), counts(embedding)],
            card_pool_slots: 2048,
            host_cache_slots: 0,
            profile_present: 0,
            reserved: 0,
            profile: ContentHashRepr::ZERO,
        }
    }

    /// **Homes that add up are admitted, and the ledger is their bytes by tier**, held by the host's
    /// `admit_unit_tiers`; homes that do not add up, or put more on disk than the load's tier, are
    /// refused; a load of a shape with no units takes no homes, and a model whose load set none has
    /// a ledger of nothing.
    ///
    /// **Mutation.** Charge host homes to the card, count the pool's slots at a table row's bytes, or
    /// skip the disk ceiling: a row fails.
    #[test]
    fn homes_are_admitted_when_they_add_up_and_answer_their_bytes() {
        let shape = flash_next();
        // ADR-0068 §4.6's box: 18,600 units on the cards, the rest in host memory; the table and the
        // embedding in host memory; nothing on disk.
        let set = homes((18_600, 6_488, 0), (0, 320_001_536, 0), (0, 248_320, 0));
        set.admit().expect("the host admits the homes");
        admit_homes(&shape, &set, 0).expect("they add up");
        let ledger = ledger_of(Some((&shape, &set)));
        assert_eq!(
            ledger.classes[UNIT_CLASS_EXPERT].card_bytes,
            18_600 * 2_613_248
        );
        assert_eq!(
            ledger.classes[UNIT_CLASS_EXPERT].host_bytes,
            6_488 * 2_613_248
        );
        assert_eq!(
            ledger.classes[UNIT_CLASS_TABLE_ROW].host_bytes,
            28_800_138_240
        );
        assert_eq!(
            ledger.classes[UNIT_CLASS_EMBEDDING_ROW].host_bytes,
            248_320 * 5120
        );
        assert_eq!(ledger.card_pool_bytes, 2048 * 2_613_248);
        admit_unit_tiers(&ledger, 0, true).expect("the host admits the ledger");
        assert!(
            admit_homes(
                &shape,
                &homes((18_600, 6_487, 0), (0, 320_001_536, 0), (0, 248_320, 0)),
                0
            )
            .is_err()
        );
        let on_disk = homes((18_600, 6_000, 488), (0, 0, 320_001_536), (0, 248_320, 0));
        let disk = 488 * 2_613_248 + 28_800_138_240;
        assert!(admit_homes(&shape, &on_disk, disk - 1).is_err());
        admit_homes(&shape, &on_disk, disk).expect("within the disk tier");
        admit_unit_tiers(&ledger_of(Some((&shape, &on_disk))), disk, true).expect("held");
        let none = tenta_device::plugin::conformance::conformance_shape();
        assert!(admit_homes(&none, &set, u64::MAX).is_err());
        let empty = ledger_of(Some((&none, &set)));
        assert_eq!(empty.placed_bytes(), Some(0));
        admit_unit_tiers(&empty, 0, false).expect("nothing placed by unit");
        assert_eq!(ledger_of(None).placed_bytes(), Some(0));
    }
}
