// =============================================================================
// File: host_backings.rs
// Description: Records exposed lengths and capacities of existing model-owned host backings during physical tests.
// Example: resident_metadata("sealed-model", &model.metadata);
// =============================================================================

use tenta_execution_artifact::{ExecutionManifest, ResidentMetadata};

#[allow(clippy::ptr_arg)]
pub(crate) fn vector<T>(owner: &str, site: &str, values: &Vec<T>) {
    assert!(values.len() <= values.capacity());
    eprintln!(
        "host_backing owner={owner} site={site} kind=Vec type={} len={} capacity={} element_bytes={} raw_capacity_bytes={} backing={:p} allocator_page_slack=unexposed",
        std::any::type_name::<T>(),
        values.len(),
        values.capacity(),
        std::mem::size_of::<T>(),
        values.capacity() * std::mem::size_of::<T>(),
        values.as_ptr(),
    );
}

#[allow(clippy::ptr_arg)]
fn string(owner: &str, site: &str, value: &String) {
    eprintln!(
        "host_backing owner={owner} site={site} kind=String len={} capacity={} element_bytes=1 raw_capacity_bytes={} backing={:p} allocator_page_slack=unexposed",
        value.len(),
        value.capacity(),
        value.capacity(),
        value.as_ptr(),
    );
}

pub(crate) fn manifest(owner: &str, value: &ExecutionManifest) {
    string(owner, "manifest.profile.name", &value.profile.name);
    string(
        owner,
        "manifest.binding_schema_id",
        &value.binding_schema_id,
    );
    vector(owner, "manifest.spans", &value.spans);
    vector(owner, "manifest.sections", &value.sections);
    vector(owner, "manifest.regions", &value.regions);
    vector(owner, "manifest.tensors", &value.tensors);
    for (index, tensor) in value.tensors.iter().enumerate() {
        string(
            owner,
            &format!("manifest.tensor[{index}].name"),
            &tensor.name,
        );
        string(
            owner,
            &format!("manifest.tensor[{index}].provenance"),
            &tensor.provenance,
        );
        vector(
            owner,
            &format!("manifest.tensor[{index}].dimensions"),
            &tensor.dimensions,
        );
        vector(
            owner,
            &format!("manifest.tensor[{index}].chunks"),
            &tensor.chunks,
        );
    }
}

pub(crate) fn resident_metadata(owner: &str, value: &ResidentMetadata) {
    string(
        owner,
        "metadata.architecture_name",
        &value.architecture_name,
    );
    vector(owner, "metadata.attention_kinds", &value.attention_kinds);
    vector(owner, "metadata.sources", &value.sources);
    vector(owner, "metadata.layers", &value.layers);
    vector(owner, "metadata.regions", &value.regions);
    for (index, source) in value.sources.iter().enumerate() {
        string(
            owner,
            &format!("metadata.source[{index}].name"),
            &source.name,
        );
        vector(
            owner,
            &format!("metadata.source[{index}].dimensions"),
            &source.source_dimensions,
        );
    }
    for (index, layer) in value.layers.iter().enumerate() {
        vector(
            owner,
            &format!("metadata.layer[{index}].planes"),
            &layer.planes,
        );
        vector(
            owner,
            &format!("metadata.layer[{index}].norms"),
            &layer.norms,
        );
    }
}

pub(crate) fn tier_plan(owner: &str, plan: &tenta_pool_runtime::weights::WeightPlan) {
    vector(owner, "tier_plan.units", &plan.units);
    for (index, unit) in plan.units.iter().enumerate() {
        vector(
            owner,
            &format!("tier_plan.unit[{index}].tensors"),
            &unit.tensors,
        );
        for (ordinal, tensor) in unit.tensors.iter().enumerate() {
            string(
                owner,
                &format!("tier_plan.unit[{index}].tensor[{ordinal}].name"),
                &tensor.name,
            );
            vector(
                owner,
                &format!("tier_plan.unit[{index}].tensor[{ordinal}].leaves"),
                &tensor.leaves,
            );
        }
    }
}

pub(crate) fn mixed_plan(owner: &str, plan: &tenta_schedule::mixed::MixedPlan) {
    vector(owner, "plan.layers", &plan.layers);
    vector(owner, "plan.vector_values", &plan.vector_values);
    vector(owner, "plan.arena_sources", &plan.arena_sources);
}
