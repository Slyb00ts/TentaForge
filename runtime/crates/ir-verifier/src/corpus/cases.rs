// =============================================================================
// File: cases.rs
// Description: The cases themselves. One minimal wrong subject per entry, each with the exact
//              structured refusal it must produce.
// Example: reject_graph_cycle() -> CaseOutcome::Refused { .. }
// =============================================================================

use super::*;

/// The index. Adding a case here is the only way one enters the corpus, and the digest over this
/// list is what makes the corpus a versioned data set rather than a folder of tests.
pub(super) const CASES: &[RejectionCase] = &[
    RejectionCase {
        id: "reject_graph_cycle",
        class: CheckClass::ValueDominanceAndSsa,
        summary: "two operations each consuming the other's result",
        run: reject_graph_cycle,
    },
    RejectionCase {
        id: "reject_use_before_def",
        class: CheckClass::ValueDominanceAndSsa,
        summary: "a value used above the operation that defines it",
        run: reject_use_before_def,
    },
    RejectionCase {
        id: "reject_dominance_violation",
        class: CheckClass::ValueDominanceAndSsa,
        summary: "a value defined in a nested region used outside it",
        run: reject_dominance_violation,
    },
    RejectionCase {
        id: "reject_duplicate_ssa_definition",
        class: CheckClass::ValueDominanceAndSsa,
        summary: "two operations defining one value",
        run: reject_duplicate_ssa_definition,
    },
    RejectionCase {
        id: "reject_dtype_mismatch",
        class: CheckClass::TypesShapesLayouts,
        summary: "an integer operand where the signature declares a float",
        run: reject_dtype_mismatch,
    },
    RejectionCase {
        id: "reject_rank_mismatch",
        class: CheckClass::TypesShapesLayouts,
        summary: "operands of different rank where the signature requires agreement",
        run: reject_rank_mismatch,
    },
    RejectionCase {
        id: "reject_axis_extent_mismatch",
        class: CheckClass::TypesShapesLayouts,
        summary: "equal rank, different extent on one axis",
        run: reject_axis_extent_mismatch,
    },
    RejectionCase {
        id: "reject_dynamic_dim_without_shape_class",
        class: CheckClass::TypesShapesLayouts,
        summary: "a symbolic axis with no shape class to specialize against",
        run: reject_dynamic_dim_without_shape_class,
    },
    RejectionCase {
        id: "reject_ragged_without_metadata",
        class: CheckClass::TypesShapesLayouts,
        summary: "a ragged operand with no row metadata",
        run: reject_ragged_without_metadata,
    },
    RejectionCase {
        id: "reject_layout_mismatch",
        class: CheckClass::TypesShapesLayouts,
        summary: "an operand whose axes are in the other order",
        run: reject_layout_mismatch,
    },
    RejectionCase {
        id: "reject_effect_understated_write",
        class: CheckClass::EffectsAndAliasing,
        summary: "an append to a state slot declaring no write",
        run: reject_effect_understated_write,
    },
    RejectionCase {
        id: "reject_effect_understated_rng",
        class: CheckClass::EffectsAndAliasing,
        summary: "a draw from a random stream declaring no rng consumption",
        run: reject_effect_understated_rng,
    },
    RejectionCase {
        id: "reject_aliasing_conflict",
        class: CheckClass::EffectsAndAliasing,
        summary: "two writes to one state slot with nothing ordering them",
        run: reject_aliasing_conflict,
    },
    RejectionCase {
        id: "reject_illegal_recompute",
        class: CheckClass::EffectsAndAliasing,
        summary: "a Mid decision to recompute an operation that draws randomness",
        run: reject_illegal_recompute,
    },
    RejectionCase {
        id: "reject_illegal_fusion_across_communication",
        class: CheckClass::EffectsAndAliasing,
        summary: "a communicating operation marked fusable",
        run: reject_illegal_fusion_across_communication,
    },
    RejectionCase {
        id: "reject_missing_dependency_token",
        class: CheckClass::AsyncDependencyCompleteness,
        summary: "an asynchronous producer consumed without awaiting its completion",
        run: reject_missing_dependency_token,
    },
    RejectionCase {
        id: "reject_incomplete_async_dependencies",
        class: CheckClass::AsyncDependencyCompleteness,
        summary: "a completion no region output token can reach",
        run: reject_incomplete_async_dependencies,
    },
    RejectionCase {
        id: "reject_illegal_sharding",
        class: CheckClass::ShardingAndCollectives,
        summary: "an axis of five split into two shards",
        run: reject_illegal_sharding,
    },
    RejectionCase {
        id: "reject_sharding_operand_count_mismatch",
        class: CheckClass::ShardingAndCollectives,
        summary: "two operands sharded a different number of ways",
        run: reject_sharding_operand_count_mismatch,
    },
    RejectionCase {
        id: "reject_collective_participant_mismatch",
        class: CheckClass::ShardingAndCollectives,
        summary: "a collective whose participants are not the communicator's",
        run: reject_collective_participant_mismatch,
    },
    RejectionCase {
        id: "reject_missing_capability",
        class: CheckClass::RequiredCapabilities,
        summary: "an operation requiring a capability the target profile never declared",
        run: reject_missing_capability,
    },
    RejectionCase {
        id: "reject_state_phase_violation",
        class: CheckClass::StateRepresentation,
        summary: "a kernel demanding `InUse` over a representation that is `AtRest`",
        run: reject_state_phase_violation,
    },
    RejectionCase {
        id: "reject_implicit_transcode",
        class: CheckClass::StateRepresentation,
        summary: "a read demanding another encoding with no transcode edge performing it",
        run: reject_implicit_transcode,
    },
    RejectionCase {
        id: "reject_lossy_edge_without_error_contract",
        class: CheckClass::NumericContract,
        summary: "a lossy edge with no pinned error contract",
        run: reject_lossy_edge_without_error_contract,
    },
    RejectionCase {
        id: "reject_lossy_edge_without_lineage",
        class: CheckClass::NumericContract,
        summary: "a lossy edge that continues no numerical lineage",
        run: reject_lossy_edge_without_lineage,
    },
    RejectionCase {
        id: "reject_unregistered_custom_position_encoding",
        class: CheckClass::RegisteredSemantics,
        summary: "`PositionEncodingSpec::Custom` naming an identity nobody registered",
        run: reject_unregistered_custom_position_encoding,
    },
    RejectionCase {
        id: "reject_unregistered_custom_attention_memory",
        class: CheckClass::RegisteredSemantics,
        summary: "`AttentionMemorySpec::Custom` naming an identity nobody registered",
        run: reject_unregistered_custom_attention_memory,
    },
    RejectionCase {
        id: "reject_unregistered_custom_backend_operation",
        class: CheckClass::RegisteredSemantics,
        summary: "a native backend region naming an identity nobody registered",
        run: reject_unregistered_custom_backend_operation,
    },
    RejectionCase {
        id: "reject_custom_version_mismatch",
        class: CheckClass::RegisteredSemantics,
        summary: "a `Custom` identity registered at another version",
        run: reject_custom_version_mismatch,
    },
    RejectionCase {
        id: "reject_custom_without_lowering",
        class: CheckClass::RegisteredSemantics,
        summary: "a registration with no decomposition and no native region",
        run: reject_custom_without_lowering,
    },
    RejectionCase {
        id: "reject_high_op_without_decomposition",
        class: CheckClass::DialectLegality,
        summary: "a high-level operation only another backend claims natively",
        run: reject_high_op_without_decomposition,
    },
    RejectionCase {
        id: "reject_indexed_sparse_lowered_to_dense",
        class: CheckClass::DialectLegality,
        summary: "indexed-sparse attention becoming dense with no index materialization",
        run: reject_indexed_sparse_lowered_to_dense,
    },
    RejectionCase {
        id: "reject_linear_recurrent_without_chunk_equivalence",
        class: CheckClass::DialectLegality,
        summary: "a linear recurrence promising nothing about chunked prefill",
        run: reject_linear_recurrent_without_chunk_equivalence,
    },
    RejectionCase {
        id: "reject_gated_delta_net_without_chunk_equivalence",
        class: CheckClass::DialectLegality,
        summary: "the same absence inside a gated DeltaNet block",
        run: reject_gated_delta_net_without_chunk_equivalence,
    },
    RejectionCase {
        id: "reject_moe_without_deterministic_tie_break",
        class: CheckClass::DialectLegality,
        summary: "a router with no rule for two experts scoring equally",
        run: reject_moe_without_deterministic_tie_break,
    },
    RejectionCase {
        id: "reject_moe_without_overflow_policy",
        class: CheckClass::DialectLegality,
        summary: "a capacity bound with no rule for the token that exceeds it",
        run: reject_moe_without_overflow_policy,
    },
    RejectionCase {
        id: "reject_output_pipeline_without_ordering_version",
        class: CheckClass::DialectLegality,
        summary: "an output pipeline that does not say which order it follows",
        run: reject_output_pipeline_without_ordering_version,
    },
    RejectionCase {
        id: "reject_output_pipeline_stage_order",
        class: CheckClass::DialectLegality,
        summary: "stages in an order the declared version does not have",
        run: reject_output_pipeline_stage_order,
    },
    RejectionCase {
        id: "reject_multimodal_placeholder_mismatch",
        class: CheckClass::DialectLegality,
        summary: "more modalities than placeholders to splice them into",
        run: reject_multimodal_placeholder_mismatch,
    },
    RejectionCase {
        id: "reject_cross_attention_unversioned_encoder_state",
        class: CheckClass::DialectLegality,
        summary: "a decoder attending to an encoder output with no schema version",
        run: reject_cross_attention_unversioned_encoder_state,
    },
    RejectionCase {
        id: "reject_position_sections_do_not_match_axes",
        class: CheckClass::DialectLegality,
        summary: "a multi-axis rotary mapping an axis onto a section nobody declared",
        run: reject_position_sections_do_not_match_axes,
    },
    RejectionCase {
        id: "reject_operation_outside_its_dialect",
        class: CheckClass::DialectLegality,
        summary: "a Mid-level operation inside a Core module",
        run: reject_operation_outside_its_dialect,
    },
    RejectionCase {
        id: "reject_target_operation_from_another_family",
        class: CheckClass::DialectLegality,
        summary: "a GPU SIMT operation in a CPU vector module",
        run: reject_target_operation_from_another_family,
    },
    RejectionCase {
        id: "reject_placement_outside_target_profile",
        class: CheckClass::DialectLegality,
        summary: "a placement hint naming a device the profile is not for",
        run: reject_placement_outside_target_profile,
    },
    RejectionCase {
        id: "reject_lowering_that_drops_effect",
        class: CheckClass::SemanticPreservation,
        summary: "a lowering whose result no longer writes the state its source wrote",
        run: reject_lowering_that_drops_effect,
    },
    RejectionCase {
        id: "reject_lowering_witness_incomplete",
        class: CheckClass::SemanticPreservation,
        summary: "a source operation the witness says nothing about",
        run: reject_lowering_witness_incomplete,
    },
    RejectionCase {
        id: "reject_oversized_graph",
        class: CheckClass::GraphBounds,
        summary: "more operations than the limit admits",
        run: reject_oversized_graph,
    },
    RejectionCase {
        id: "reject_region_depth_limit",
        class: CheckClass::GraphBounds,
        summary: "regions nested deeper than the limit admits",
        run: reject_region_depth_limit,
    },
    RejectionCase {
        id: "reject_undefined_value",
        class: CheckClass::ValueDominanceAndSsa,
        summary: "an operand nothing in the module defines",
        run: reject_undefined_value,
    },
    RejectionCase {
        id: "reject_operand_count_mismatch",
        class: CheckClass::TypesShapesLayouts,
        summary: "fewer operands than the signature declares",
        run: reject_operand_count_mismatch,
    },
    RejectionCase {
        id: "reject_result_count_mismatch",
        class: CheckClass::TypesShapesLayouts,
        summary: "an operation producing nothing where the signature declares a result",
        run: reject_result_count_mismatch,
    },
    RejectionCase {
        id: "reject_shard_axis_out_of_range",
        class: CheckClass::ShardingAndCollectives,
        summary: "a shard axis past the rank of the value it shards",
        run: reject_shard_axis_out_of_range,
    },
    RejectionCase {
        id: "reject_sharded_dynamic_axis",
        class: CheckClass::ShardingAndCollectives,
        summary: "a shard over an axis whose extent is not known at graph construction",
        run: reject_sharded_dynamic_axis,
    },
    RejectionCase {
        id: "reject_unknown_communicator",
        class: CheckClass::ShardingAndCollectives,
        summary: "a collective against a communicator the module never declared",
        run: reject_unknown_communicator,
    },
    RejectionCase {
        id: "reject_unknown_state_slot",
        class: CheckClass::StateRepresentation,
        summary: "an access to a state slot the module never declared",
        run: reject_unknown_state_slot,
    },
    RejectionCase {
        id: "reject_transcode_source_mismatch",
        class: CheckClass::StateRepresentation,
        summary: "a transcode declaring a source the slot is not in",
        run: reject_transcode_source_mismatch,
    },
    RejectionCase {
        id: "reject_unknown_dependency_token",
        class: CheckClass::AsyncDependencyCompleteness,
        summary: "awaiting a completion nothing publishes",
        run: reject_unknown_dependency_token,
    },
    RejectionCase {
        id: "reject_duplicate_completion_token",
        class: CheckClass::AsyncDependencyCompleteness,
        summary: "two operations publishing one completion",
        run: reject_duplicate_completion_token,
    },
    RejectionCase {
        id: "reject_unregistered_operation",
        class: CheckClass::RegisteredSemantics,
        summary: "an operation whose semantics were never registered",
        run: reject_unregistered_operation,
    },
    RejectionCase {
        id: "reject_incomplete_operation_semantics",
        class: CheckClass::RegisteredSemantics,
        summary: "a registration with no signature",
        run: reject_incomplete_operation_semantics,
    },
    RejectionCase {
        id: "reject_conflicting_operation_semantics",
        class: CheckClass::RegisteredSemantics,
        summary: "one identity registered twice over two different bodies",
        run: reject_conflicting_operation_semantics,
    },
    RejectionCase {
        id: "reject_operation_not_in_domain",
        class: CheckClass::DialectLegality,
        summary: "a vision operation inside a language module",
        run: reject_operation_not_in_domain,
    },
    RejectionCase {
        id: "reject_unknown_output_ordering_version",
        class: CheckClass::DialectLegality,
        summary: "an ordering version this build does not know",
        run: reject_unknown_output_ordering_version,
    },
    RejectionCase {
        id: "reject_cross_attention_cache_without_state_write",
        class: CheckClass::DialectLegality,
        summary: "cached cross-attention projections declaring no write to state",
        run: reject_cross_attention_cache_without_state_write,
    },
    RejectionCase {
        id: "reject_multimodal_placeholder_unknown_modality",
        class: CheckClass::DialectLegality,
        summary: "a placeholder for a modality the assembly does not take",
        run: reject_multimodal_placeholder_unknown_modality,
    },
    RejectionCase {
        id: "reject_position_section_unmapped",
        class: CheckClass::DialectLegality,
        summary: "a rotary section no axis maps onto",
        run: reject_position_section_unmapped,
    },
    RejectionCase {
        id: "reject_understated_communication",
        class: CheckClass::EffectsAndAliasing,
        summary: "a send declaring no communication",
        run: reject_understated_communication,
    },
    RejectionCase {
        id: "reject_illegal_recompute_of_a_state_write",
        class: CheckClass::EffectsAndAliasing,
        summary: "a Mid decision to recompute an operation that writes state",
        run: reject_illegal_recompute_of_a_state_write,
    },
    RejectionCase {
        id: "reject_lowering_witness_unknown_op",
        class: CheckClass::SemanticPreservation,
        summary: "a witness naming a result operation the lowered module does not hold",
        run: reject_lowering_witness_unknown_op,
    },
    RejectionCase {
        id: "reject_value_limit_exceeded",
        class: CheckClass::GraphBounds,
        summary: "more values than the limit admits",
        run: reject_value_limit_exceeded,
    },
    RejectionCase {
        id: "reject_operand_limit_exceeded",
        class: CheckClass::GraphBounds,
        summary: "an arity past the limit",
        run: reject_operand_limit_exceeded,
    },
    RejectionCase {
        id: "reject_duplicate_operation_id",
        class: CheckClass::ValueDominanceAndSsa,
        summary: "two operations carrying one identity",
        run: reject_duplicate_operation_id,
    },
    RejectionCase {
        id: "reject_duplicate_region_id",
        class: CheckClass::ValueDominanceAndSsa,
        summary: "two regions carrying one identity, which is what dominance compares",
        run: reject_duplicate_region_id,
    },
    RejectionCase {
        id: "reject_result_type_mismatch",
        class: CheckClass::TypesShapesLayouts,
        summary: "a result whose element is not the one the signature declares",
        run: reject_result_type_mismatch,
    },
    RejectionCase {
        id: "reject_aliasing_conflict_across_regions",
        class: CheckClass::EffectsAndAliasing,
        summary: "a write inside a loop body and a write beside it, to one slot, unordered",
        run: reject_aliasing_conflict_across_regions,
    },
    RejectionCase {
        id: "reject_transcode_in_nested_region",
        class: CheckClass::StateRepresentation,
        summary: "a transcode on a path that may not run",
        run: reject_transcode_in_nested_region,
    },
    RejectionCase {
        id: "reject_custom_family_mismatch",
        class: CheckClass::RegisteredSemantics,
        summary: "a position encoding used as an attention memory",
        run: reject_custom_family_mismatch,
    },
    RejectionCase {
        id: "reject_unregistered_state_encoding",
        class: CheckClass::RegisteredSemantics,
        summary: "a state slot declared in an encoding nobody registered",
        run: reject_unregistered_state_encoding,
    },
    RejectionCase {
        id: "reject_state_encoding_family_mismatch",
        class: CheckClass::RegisteredSemantics,
        summary: "a transcode into a position encoding used as a state encoding",
        run: reject_state_encoding_family_mismatch,
    },
    RejectionCase {
        id: "reject_unregistered_spec_reference",
        class: CheckClass::RegisteredSemantics,
        summary: "a router score function nobody registered",
        run: reject_unregistered_spec_reference,
    },
    RejectionCase {
        id: "reject_indexed_sparse_numeric_contract_changed",
        class: CheckClass::DialectLegality,
        summary: "an index materialization graded against another numeric contract",
        run: reject_indexed_sparse_numeric_contract_changed,
    },
    RejectionCase {
        id: "reject_indexed_sparse_lowered_out_of_the_high_dialect",
        class: CheckClass::DialectLegality,
        summary: "indexed-sparse attention lowered to Core, where no attention spec survives",
        run: reject_indexed_sparse_lowered_out_of_the_high_dialect,
    },
    RejectionCase {
        id: "reject_duplicate_lowering_step",
        class: CheckClass::SemanticPreservation,
        summary: "two witness steps claiming one source operation",
        run: reject_duplicate_lowering_step,
    },
    RejectionCase {
        id: "reject_lowering_that_drops_rng",
        class: CheckClass::SemanticPreservation,
        summary: "a lowering whose result no longer draws randomness",
        run: reject_lowering_that_drops_rng,
    },
    RejectionCase {
        id: "reject_lowering_that_drops_communication",
        class: CheckClass::SemanticPreservation,
        summary: "a lowering whose result no longer communicates",
        run: reject_lowering_that_drops_communication,
    },
    RejectionCase {
        id: "reject_lowering_that_drops_fallibility",
        class: CheckClass::SemanticPreservation,
        summary: "a lowering whose result can no longer fail",
        run: reject_lowering_that_drops_fallibility,
    },
    RejectionCase {
        id: "reject_lowering_that_drops_an_allocation",
        class: CheckClass::SemanticPreservation,
        summary: "a lowering whose result allocates nothing where its source did",
        run: reject_lowering_that_drops_an_allocation,
    },
    RejectionCase {
        id: "reject_lowering_that_adds_a_state_write",
        class: CheckClass::SemanticPreservation,
        summary: "a lowering whose result writes a state slot its source did not",
        run: reject_lowering_that_adds_a_state_write,
    },
    RejectionCase {
        id: "reject_lowering_that_adds_rng",
        class: CheckClass::SemanticPreservation,
        summary: "a lowering whose result draws randomness its source did not",
        run: reject_lowering_that_adds_rng,
    },
    RejectionCase {
        id: "reject_lowering_whose_result_breaches_the_bounds",
        class: CheckClass::GraphBounds,
        summary: "a lowered module past the operation limit, reported as the bound and not as a dropped effect",
        run: reject_lowering_whose_result_breaches_the_bounds,
    },
    RejectionCase {
        id: "reject_transcode_declared_exact",
        class: CheckClass::NumericContract,
        summary: "a transcode between two encodings carrying the constructor's default exactness",
        run: reject_transcode_declared_exact,
    },
    RejectionCase {
        id: "reject_schedulable_region_that_communicates",
        class: CheckClass::EffectsAndAliasing,
        summary: "a schedulable region holding an operation that communicates",
        run: reject_schedulable_region_that_communicates,
    },
    RejectionCase {
        id: "reject_scheduling_decision_outside_mid",
        class: CheckClass::DialectLegality,
        summary: "a Core operation declaring itself a schedulable region",
        run: reject_scheduling_decision_outside_mid,
    },
    RejectionCase {
        id: "reject_dense_kv_without_heads",
        class: CheckClass::DialectLegality,
        summary: "a dense KV attention over zero key/value heads",
        run: reject_dense_kv_without_heads,
    },
    RejectionCase {
        id: "reject_dense_kv_heads_not_grouped",
        class: CheckClass::DialectLegality,
        summary: "query heads that do not group evenly over the key/value heads",
        run: reject_dense_kv_heads_not_grouped,
    },
    RejectionCase {
        id: "reject_dense_kv_without_head_dimension",
        class: CheckClass::DialectLegality,
        summary: "a dense KV attention with a head dimension of zero",
        run: reject_dense_kv_without_head_dimension,
    },
    RejectionCase {
        id: "reject_zero_attention_window",
        class: CheckClass::DialectLegality,
        summary: "a sliding window of width zero",
        run: reject_zero_attention_window,
    },
    RejectionCase {
        id: "reject_zero_latent_dimension",
        class: CheckClass::DialectLegality,
        summary: "a latent projection onto zero dimensions",
        run: reject_zero_latent_dimension,
    },
    RejectionCase {
        id: "reject_indexed_sparse_without_top_k",
        class: CheckClass::DialectLegality,
        summary: "an indexed-sparse attention selecting zero keys",
        run: reject_indexed_sparse_without_top_k,
    },
    RejectionCase {
        id: "reject_index_version_disagrees_with_its_identity",
        class: CheckClass::DialectLegality,
        summary: "a declared index version beside an identity carrying another",
        run: reject_index_version_disagrees_with_its_identity,
    },
    RejectionCase {
        id: "reject_zero_recurrent_state_dimension",
        class: CheckClass::DialectLegality,
        summary: "a recurrence carrying no state",
        run: reject_zero_recurrent_state_dimension,
    },
    RejectionCase {
        id: "reject_zero_recurrent_state_extent",
        class: CheckClass::DialectLegality,
        summary: "a recurrent matrix with a zero extent",
        run: reject_zero_recurrent_state_extent,
    },
    RejectionCase {
        id: "reject_zero_convolution_kernel_width",
        class: CheckClass::DialectLegality,
        summary: "a convolution state whose kernel spans no tokens",
        run: reject_zero_convolution_kernel_width,
    },
    RejectionCase {
        id: "reject_zero_convolution_channels",
        class: CheckClass::DialectLegality,
        summary: "a convolution state over no channels",
        run: reject_zero_convolution_channels,
    },
    RejectionCase {
        id: "reject_zero_relative_position_buckets",
        class: CheckClass::DialectLegality,
        summary: "a relative position bias with no buckets",
        run: reject_zero_relative_position_buckets,
    },
    RejectionCase {
        id: "reject_zero_relative_position_max_distance",
        class: CheckClass::DialectLegality,
        summary: "a relative position bias whose maximum distance is zero",
        run: reject_zero_relative_position_max_distance,
    },
    RejectionCase {
        id: "reject_non_positive_yarn_factor",
        class: CheckClass::DialectLegality,
        summary: "a YaRN stretch by a factor of zero",
        run: reject_non_positive_yarn_factor,
    },
    RejectionCase {
        id: "reject_malformed_yarn_ramp",
        class: CheckClass::DialectLegality,
        summary: "a YaRN ramp whose fast bound is below its slow one",
        run: reject_malformed_yarn_ramp,
    },
    RejectionCase {
        id: "reject_zero_spatial_merge_factor",
        class: CheckClass::DialectLegality,
        summary: "a spatial merge of zero neighbouring patches",
        run: reject_zero_spatial_merge_factor,
    },
    RejectionCase {
        id: "reject_zero_temporal_stride",
        class: CheckClass::DialectLegality,
        summary: "a temporal axis mapping every frame onto one position",
        run: reject_zero_temporal_stride,
    },
    RejectionCase {
        id: "reject_expert_capacity_factor_out_of_range",
        class: CheckClass::DialectLegality,
        summary: "an expert capacity factor with a zero numerator",
        run: reject_expert_capacity_factor_out_of_range,
    },
];

/// The first refusal of a set, for a fixture step that was supposed to succeed.
///
/// A reference module that does not verify is a broken fixture, not a passing case, so this turns
/// it into `Unbuildable` by way of the `?` in the case body.
fn first_refusal(refusals: RefusalSet) -> Refusal {
    refusals
        .as_slice()
        .first()
        .cloned()
        .unwrap_or_else(|| Refusal::malformed_specification(SpecificationDefect::ZeroLimit))
}

// ---- value dominance and SSA -------------------------------------------------------------------

case_fn!(reject_graph_cycle, {
    let fixture = Fixture::new()?;
    let unary = fixture.operation("unary")?;
    let module = core_module(vec![
        core_op(1, unary.clone(), CorePayload::Tensor)
            .with_operands(vec![ValueId::new(2)])
            .with_result(fixture.value(1, vec![4])?),
        core_op(2, unary, CorePayload::Tensor)
            .with_operands(vec![ValueId::new(1)])
            .with_result(fixture.value(2, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::ValueDominanceAndSsa,
            Location::Region(RegionId::new(0)),
            RefusalKind::CyclicDependency {
                cycle: vec![OpId::new(1), OpId::new(2)],
            },
        ),
    ))
});

case_fn!(reject_use_before_def, {
    let fixture = Fixture::new()?;
    let module = core_module(vec![
        core_op(1, fixture.operation("unary")?, CorePayload::Tensor)
            .with_operands(vec![ValueId::new(2)])
            .with_result(fixture.value(1, vec![4])?),
        core_op(2, fixture.operation("source")?, CorePayload::Tensor)
            .with_result(fixture.value(2, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::ValueDominanceAndSsa,
            Location::Op(OpId::new(1)),
            RefusalKind::UseBeforeDefinition {
                value: ValueId::new(2),
                defined_by: OpId::new(2),
            },
        ),
    ))
});

case_fn!(reject_dominance_violation, {
    let fixture = Fixture::new()?;
    let source = fixture.operation("source")?;
    let inner = Region::new(RegionId::new(1)).with_ops(vec![
        core_op(3, source.clone(), CorePayload::Tensor).with_result(fixture.value(3, vec![4])?),
    ]);
    let mut outer = core_op(1, source, CorePayload::Tensor).with_result(fixture.value(1, vec![4])?);
    outer.regions.push(inner);
    let module = core_module(vec![
        outer,
        core_op(2, fixture.operation("unary")?, CorePayload::Tensor)
            .with_operands(vec![ValueId::new(3)])
            .with_result(fixture.value(2, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::ValueDominanceAndSsa,
            Location::Op(OpId::new(2)),
            RefusalKind::DominanceViolation {
                value: ValueId::new(3),
                defined_in: RegionId::new(1),
                used_in: RegionId::new(0),
            },
        ),
    ))
});

case_fn!(reject_duplicate_ssa_definition, {
    let fixture = Fixture::new()?;
    let source = fixture.operation("source")?;
    let module = core_module(vec![
        core_op(1, source.clone(), CorePayload::Tensor).with_result(fixture.value(1, vec![4])?),
        core_op(2, source, CorePayload::Tensor).with_result(fixture.value(1, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::ValueDominanceAndSsa,
            Location::Value(ValueId::new(1)),
            RefusalKind::DuplicateDefinition {
                value: ValueId::new(1),
            },
        ),
    ))
});

// ---- types, shapes and layouts -------------------------------------------------------------------

case_fn!(reject_dtype_mismatch, {
    let fixture = Fixture::new()?;
    let input = Value::new(
        ValueId::new(1),
        fixture.value_type(vec![4], &fixture.i32_element)?,
    );
    let module = Module {
        inputs: vec![input],
        ..core_module(vec![
            core_op(1, fixture.operation("float-only")?, CorePayload::Tensor)
                .with_operands(vec![ValueId::new(1)])
                .with_result(fixture.value(2, vec![4])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::TypesShapesLayouts,
            Location::Op(OpId::new(1)),
            RefusalKind::ElementTypeMismatch {
                role: ValueRole::Operand,
                index: 0,
                expected: Box::new(fixture.f32_element.clone()),
                found: Box::new(fixture.i32_element.clone()),
            },
        ),
    ))
});

case_fn!(reject_rank_mismatch, {
    let fixture = Fixture::new()?;
    let module = Module {
        inputs: vec![fixture.value(1, vec![4, 8])?, fixture.value(2, vec![4])?],
        ..core_module(vec![
            core_op(1, fixture.operation("binary-equal")?, CorePayload::Tensor)
                .with_operands(vec![ValueId::new(1), ValueId::new(2)])
                .with_result(fixture.value(3, vec![4, 8])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::TypesShapesLayouts,
            Location::Op(OpId::new(1)),
            RefusalKind::RankMismatch {
                role: ValueRole::Operand,
                index: 1,
                expected: 2,
                found: 1,
            },
        ),
    ))
});

case_fn!(reject_axis_extent_mismatch, {
    let fixture = Fixture::new()?;
    let module = Module {
        inputs: vec![
            fixture.value(1, vec![4, 8])?,
            fixture.value(2, vec![4, 16])?,
        ],
        ..core_module(vec![
            core_op(1, fixture.operation("binary-equal")?, CorePayload::Tensor)
                .with_operands(vec![ValueId::new(1), ValueId::new(2)])
                .with_result(fixture.value(3, vec![4, 8])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::TypesShapesLayouts,
            Location::Op(OpId::new(1)),
            RefusalKind::DimensionMismatch {
                operand: 1,
                axis: 1,
                expected: 8,
                found: 16,
            },
        ),
    ))
});

case_fn!(reject_dynamic_dim_without_shape_class, {
    let fixture = Fixture::new()?;
    let symbol = DimSymbol::new("seq").map_err(tensor_refusal)?;
    let value_type = ValueType::new(
        TensorTypeDraft {
            shape: ShapeExpr::Symbolic(vec![DimExpr::Symbolic(symbol.clone())]),
            element: fixture.f32_element.clone(),
            logical_layout: layout(1)?,
            sparsity: None,
        },
        fixture.registry.numeric(),
    )?;
    let module = Module {
        inputs: vec![Value::new(ValueId::new(1), value_type)],
        ..core_module(Vec::new())
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::TypesShapesLayouts,
            Location::Value(ValueId::new(1)),
            RefusalKind::DynamicDimensionWithoutShapeClass { symbol },
        ),
    ))
});

case_fn!(reject_ragged_without_metadata, {
    let fixture = Fixture::new()?;
    let ragged = RaggedShape::new(vec![2, 3], Shape::new(vec![4])).map_err(tensor_refusal)?;
    let value_type = ValueType::new(
        TensorTypeDraft {
            shape: ShapeExpr::Ragged(ragged),
            element: fixture.f32_element.clone(),
            logical_layout: layout(2)?,
            sparsity: None,
        },
        fixture.registry.numeric(),
    )?;
    let module = Module {
        inputs: vec![Value::new(ValueId::new(1), value_type)],
        ..core_module(vec![
            core_op(1, fixture.operation("unary")?, CorePayload::Tensor)
                .with_operands(vec![ValueId::new(1)])
                .with_result(fixture.value(2, vec![4])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::TypesShapesLayouts,
            Location::Op(OpId::new(1)),
            RefusalKind::RaggedOperandWithoutMetadata { operand: 0 },
        ),
    ))
});

case_fn!(reject_layout_mismatch, {
    let fixture = Fixture::new()?;
    let expected = named_layout(&["batch", "dim"])?;
    let found = named_layout(&["dim", "batch"])?;
    let value_type = ValueType::new(
        TensorTypeDraft {
            shape: ShapeExpr::Static(Shape::new(vec![4, 8])),
            element: fixture.f32_element.clone(),
            logical_layout: found.clone(),
            sparsity: None,
        },
        fixture.registry.numeric(),
    )?;
    let module = Module {
        inputs: vec![Value::new(ValueId::new(1), value_type)],
        ..core_module(vec![
            core_op(1, fixture.operation("batch-major")?, CorePayload::Tensor)
                .with_operands(vec![ValueId::new(1)])
                .with_result(fixture.value(2, vec![4, 8])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::TypesShapesLayouts,
            Location::Op(OpId::new(1)),
            RefusalKind::LayoutMismatch {
                role: ValueRole::Operand,
                index: 0,
                expected: Box::new(expected),
                found: Box::new(found),
            },
        ),
    ))
});

// ---- effects and aliasing -------------------------------------------------------------------------

case_fn!(reject_effect_understated_write, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    let module = Module {
        state: vec![StateRepresentation::new(
            slot,
            StateEncodingPhase::InUse,
            fixture.encoding_in_use.clone(),
        )],
        ..core_module(vec![
            core_op(
                1,
                fixture.operation("state-write-silent")?,
                CorePayload::StateAccess(StateAccessContract::new(
                    slot,
                    StateAccessOperation::Append,
                    StateEncodingPhase::InUse,
                    fixture.encoding_in_use.clone(),
                )),
            )
            .with_result(fixture.value(1, vec![4])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::EffectsAndAliasing,
            Location::Op(OpId::new(1)),
            RefusalKind::UnderstatedWrite,
        ),
    ))
});

case_fn!(reject_effect_understated_rng, {
    let fixture = Fixture::new()?;
    let stream = RngStreamId::new(semantic_name("sampling")?);
    let module = core_module(vec![
        core_op(
            1,
            fixture.operation("rng-silent")?,
            CorePayload::Rng(RngDraw { stream }),
        )
        .with_result(fixture.value(1, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::EffectsAndAliasing,
            Location::Op(OpId::new(1)),
            RefusalKind::UnderstatedRng,
        ),
    ))
});

case_fn!(reject_aliasing_conflict, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    let write = |id: u32, value: Value| -> Result<Op, Refusal> {
        Ok(core_op(
            id,
            fixture.operation("state-write")?,
            CorePayload::StateAccess(StateAccessContract::new(
                slot,
                StateAccessOperation::Overwrite,
                StateEncodingPhase::InUse,
                fixture.encoding_in_use.clone(),
            )),
        )
        .with_result(value)
        .with_effects(EffectSet::pure().with_write(ResourceRef::State(slot))))
    };
    let module = Module {
        state: vec![StateRepresentation::new(
            slot,
            StateEncodingPhase::InUse,
            fixture.encoding_in_use.clone(),
        )],
        ..core_module(vec![
            write(1, fixture.value(1, vec![4])?)?,
            write(2, fixture.value(2, vec![4])?)?,
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::EffectsAndAliasing,
            Location::Op(OpId::new(1)),
            RefusalKind::AliasingConflict {
                resource: ResourceRef::State(slot),
                other: OpId::new(2),
            },
        ),
    ))
});

case_fn!(reject_illegal_recompute, {
    let fixture = Fixture::new()?;
    let module = Module {
        body: Region::new(RegionId::new(0)).with_ops(vec![
            Op::new(
                OpId::new(1),
                fixture.operation("mid-rng")?,
                OperationPayload::Mid(Box::new(MidDecisions {
                    fusion: FusionBoundary::Barrier,
                    materialization: Materialization::Recompute,
                    placement: None,
                    quantization: None,
                })),
            )
            .with_result(fixture.value(1, vec![4])?)
            .with_effects(EffectSet::pure().with_rng()),
        ]),
        ..Module::empty(Dialect::Mid)
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::EffectsAndAliasing,
            Location::Op(OpId::new(1)),
            RefusalKind::IllegalRecompute {
                obstacle: RecomputeObstacle::ConsumesRng,
            },
        ),
    ))
});

case_fn!(reject_illegal_fusion_across_communication, {
    let fixture = Fixture::new()?;
    let module = Module {
        body: Region::new(RegionId::new(0)).with_ops(vec![
            Op::new(
                OpId::new(1),
                fixture.operation("mid-collective")?,
                OperationPayload::Mid(Box::new(MidDecisions {
                    fusion: FusionBoundary::Fusable,
                    materialization: Materialization::Cache,
                    placement: None,
                    quantization: None,
                })),
            )
            .with_result(fixture.value(1, vec![4])?)
            .with_effects(EffectSet::pure().with_communication()),
        ]),
        ..Module::empty(Dialect::Mid)
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::EffectsAndAliasing,
            Location::Op(OpId::new(1)),
            RefusalKind::IllegalFusionAcrossCommunication,
        ),
    ))
});

// ---- asynchronous dependencies ----------------------------------------------------------------------

case_fn!(reject_missing_dependency_token, {
    let fixture = Fixture::new()?;
    let token = TokenId::new(7);
    let mut producer = core_op(1, fixture.operation("async-source")?, CorePayload::Tensor)
        .with_result(fixture.value(1, vec![4])?);
    producer.completion = Some(token);
    let mut body = Region::new(RegionId::new(0)).with_ops(vec![
        producer,
        core_op(2, fixture.operation("unary")?, CorePayload::Tensor)
            .with_operands(vec![ValueId::new(1)])
            .with_result(fixture.value(2, vec![4])?),
    ]);
    body.result_tokens.insert(token);
    let module = Module {
        body,
        ..Module::empty(Dialect::Core)
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::AsyncDependencyCompleteness,
            Location::Op(OpId::new(2)),
            RefusalKind::MissingDependencyToken {
                producer: OpId::new(1),
                value: ValueId::new(1),
            },
        ),
    ))
});

case_fn!(reject_incomplete_async_dependencies, {
    let fixture = Fixture::new()?;
    let token = TokenId::new(7);
    let mut producer = core_op(1, fixture.operation("async-source")?, CorePayload::Tensor)
        .with_result(fixture.value(1, vec![4])?);
    producer.completion = Some(token);
    let mut consumer = core_op(2, fixture.operation("unary")?, CorePayload::Tensor)
        .with_operands(vec![ValueId::new(1)])
        .with_result(fixture.value(2, vec![4])?);
    consumer.awaits.insert(token);
    let module = core_module(vec![producer, consumer]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::AsyncDependencyCompleteness,
            Location::Region(RegionId::new(0)),
            RefusalKind::UnreachableCompletion { token },
        ),
    ))
});

// ---- sharding and collectives -------------------------------------------------------------------------

case_fn!(reject_illegal_sharding, {
    let fixture = Fixture::new()?;
    let mut op = core_op(1, fixture.operation("source")?, CorePayload::Tensor)
        .with_result(fixture.value(1, vec![5])?);
    op.sharding = Some(ShardingSpec::new(0, 2)?);
    let module = core_module(vec![op]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::ShardingAndCollectives,
            Location::Op(OpId::new(1)),
            RefusalKind::ShardAxisNotDivisible {
                axis: 0,
                extent: 5,
                shards: 2,
            },
        ),
    ))
});

case_fn!(reject_sharding_operand_count_mismatch, {
    let fixture = Fixture::new()?;
    let sharded = |id: u32, value: Value, shards: u32| -> Result<Op, Refusal> {
        let mut op =
            core_op(id, fixture.operation("source")?, CorePayload::Tensor).with_result(value);
        op.sharding = Some(ShardingSpec::new(0, shards)?);
        Ok(op)
    };
    let module = core_module(vec![
        sharded(1, fixture.value(1, vec![8])?, 2)?,
        sharded(2, fixture.value(2, vec![8])?, 4)?,
        core_op(3, fixture.operation("binary-equal")?, CorePayload::Tensor)
            .with_operands(vec![ValueId::new(1), ValueId::new(2)])
            .with_result(fixture.value(3, vec![8])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::ShardingAndCollectives,
            Location::Op(OpId::new(3)),
            RefusalKind::ShardCountMismatch {
                operand: 1,
                expected: 2,
                found: 4,
            },
        ),
    ))
});

case_fn!(reject_collective_participant_mismatch, {
    let fixture = Fixture::new()?;
    let communicator = CommunicatorId::new(1);
    let membership: BTreeSet<ParticipantId> = [ParticipantId::new(1), ParticipantId::new(2)]
        .into_iter()
        .collect();
    let declared: BTreeSet<ParticipantId> = [ParticipantId::new(1), ParticipantId::new(3)]
        .into_iter()
        .collect();
    let module = Module {
        communicators: vec![CommunicatorMembership::new(
            communicator,
            membership.clone(),
        )?],
        ..core_module(vec![
            core_op(
                1,
                fixture.operation("collective")?,
                CorePayload::Collective(CollectiveParticipation {
                    communicator,
                    participants: declared.clone(),
                }),
            )
            .with_result(fixture.value(1, vec![4])?)
            .with_effects(EffectSet::pure().with_communication()),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::ShardingAndCollectives,
            Location::Op(OpId::new(1)),
            RefusalKind::CollectiveParticipantMismatch {
                declared,
                membership,
            },
        ),
    ))
});

// ---- capabilities -----------------------------------------------------------------------------------

case_fn!(reject_missing_capability, {
    let fixture = Fixture::new()?;
    let capability = CapabilityId::new("tentaforge", "matrix-cores", 1).map_err(core_refusal)?;
    let module = core_module(vec![
        core_op(
            1,
            fixture.operation("needs-capability")?,
            CorePayload::Tensor,
        )
        .with_result(fixture.value(1, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::RequiredCapabilities,
            Location::Op(OpId::new(1)),
            RefusalKind::MissingCapability {
                unsupported: Box::new(Unsupported::new(
                    UnsupportedSubject::Capability(capability),
                    UnsupportedReason::NotDeclared,
                )),
            },
        ),
    ))
});

// ---- state representation -----------------------------------------------------------------------------

case_fn!(reject_state_phase_violation, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    let module = Module {
        state: vec![StateRepresentation::new(
            slot,
            StateEncodingPhase::AtRest,
            fixture.encoding_at_rest.clone(),
        )],
        ..core_module(vec![
            core_op(
                1,
                fixture.operation("state-write-silent")?,
                CorePayload::StateAccess(StateAccessContract::new(
                    slot,
                    StateAccessOperation::Read,
                    StateEncodingPhase::InUse,
                    fixture.encoding_at_rest.clone(),
                )),
            )
            .with_result(fixture.value(1, vec![4])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::StateRepresentation,
            Location::Op(OpId::new(1)),
            RefusalKind::StatePhaseViolation {
                slot,
                required: StateEncodingPhase::InUse,
                actual: StateEncodingPhase::AtRest,
            },
        ),
    ))
});

case_fn!(reject_implicit_transcode, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    let module = Module {
        state: vec![StateRepresentation::new(
            slot,
            StateEncodingPhase::InUse,
            fixture.encoding_at_rest.clone(),
        )],
        ..core_module(vec![
            core_op(
                1,
                fixture.operation("state-write-silent")?,
                CorePayload::StateAccess(StateAccessContract::new(
                    slot,
                    StateAccessOperation::Read,
                    StateEncodingPhase::InUse,
                    fixture.encoding_in_use.clone(),
                )),
            )
            .with_result(fixture.value(1, vec![4])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::StateRepresentation,
            Location::Op(OpId::new(1)),
            RefusalKind::ImplicitTranscode {
                slot,
                from: Box::new(fixture.encoding_at_rest.clone()),
                to: Box::new(fixture.encoding_in_use.clone()),
            },
        ),
    ))
});

// ---- numeric contract ------------------------------------------------------------------------------------

/// A complete lossy edge: an error contract and a lineage root, both pinned.
///
/// A transcode between two different state encodings has to say which of the two it is, and saying
/// "lossy" without a contract and a lineage is refused by `check_numeric_contract`. This is the
/// declaration a legal transcode makes.
fn transcode_op(
    id: u32,
    semantics: RegisteredSemanticId,
    transcode: tenta_ir::StateTranscode,
) -> Result<Op, Refusal> {
    let lossy = transcode.from().encoding != transcode.to().encoding;
    let mut op = core_op(id, semantics, CorePayload::StateTranscode(transcode));
    if lossy {
        op.exactness = declared_lossy()?;
    }
    Ok(op)
}

fn declared_lossy() -> Result<EdgeExactness, Refusal> {
    Ok(EdgeExactness::Lossy(LossyEdge {
        error_contract: Some(ErrorContractRef::new(content_hash("transcode-error")?)),
        lineage: Some(NumericalLineageRoot::new(content_hash(
            "transcode-lineage",
        )?)),
    }))
}

fn lossy_module(fixture: &Fixture, edge: LossyEdge) -> Result<Module, Refusal> {
    let mut op = core_op(1, fixture.operation("source")?, CorePayload::Tensor)
        .with_result(fixture.value(1, vec![4])?);
    op.exactness = EdgeExactness::Lossy(edge);
    Ok(core_module(vec![op]))
}

case_fn!(reject_lossy_edge_without_error_contract, {
    let fixture = Fixture::new()?;
    let module = lossy_module(
        &fixture,
        LossyEdge {
            error_contract: None,
            lineage: Some(NumericalLineageRoot::new(content_hash("lineage")?)),
        },
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::NumericContract,
            Location::Op(OpId::new(1)),
            RefusalKind::LossyEdgeWithoutErrorContract,
        ),
    ))
});

case_fn!(reject_lossy_edge_without_lineage, {
    let fixture = Fixture::new()?;
    let module = lossy_module(
        &fixture,
        LossyEdge {
            error_contract: Some(ErrorContractRef::new(content_hash("error-contract")?)),
            lineage: None,
        },
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::NumericContract,
            Location::Op(OpId::new(1)),
            RefusalKind::LossyEdgeWithoutLineage,
        ),
    ))
});

// ---- registered semantics -----------------------------------------------------------------------------------

fn unregistered_id() -> Result<RegisteredSemanticId, Refusal> {
    Ok(RegisteredSemanticId::new(
        namespace()?,
        semantic_name("nobody-registered-this")?,
        SemanticVersion::new(1),
        content_hash("custom-schema")?,
    ))
}

fn high_spec_module(
    fixture: &Fixture,
    domain: DomainDialect,
    operation: &str,
    spec: HighSemanticSpec,
) -> Result<Module, Refusal> {
    Ok(high_module(
        domain,
        vec![
            high_op(1, fixture.operation(operation)?, domain, Some(spec))
                .with_result(fixture.value(1, vec![4])?),
        ],
    ))
}

case_fn!(reject_unregistered_custom_position_encoding, {
    let fixture = Fixture::new()?;
    let id = unregistered_id()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::PositionEncoding(LayeredPositionEncoding {
            encoding: PositionEncodingSpec::Custom(CustomPositionEncodingId::new(id.clone())),
            layers: LayerAssignment::AllLayers,
        }),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::RegisteredSemantics,
            Location::Op(OpId::new(1)),
            RefusalKind::UnregisteredCustom {
                family: CustomFamily::PositionEncoding,
                id: Box::new(id),
            },
        ),
    ))
});

case_fn!(reject_unregistered_custom_attention_memory, {
    let fixture = Fixture::new()?;
    let id = unregistered_id()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::AttentionMemory(AttentionMemorySpec::Custom(
            CustomAttentionMemoryId::new(id.clone()),
        )),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::RegisteredSemantics,
            Location::Op(OpId::new(1)),
            RefusalKind::UnregisteredCustom {
                family: CustomFamily::AttentionMemory,
                id: Box::new(id),
            },
        ),
    ))
});

case_fn!(reject_unregistered_custom_backend_operation, {
    let fixture = Fixture::new()?;
    let id = unregistered_id()?;
    let op = Op::new(
        OpId::new(1),
        fixture.operation("high")?,
        OperationPayload::High(Box::new(HighPayload {
            domain: DomainDialect::Language,
            spec: None,
            custom_backend: Some(CustomBackendOperation {
                operation: CustomOperationId::new(id.clone()),
                backend: backend()?,
            }),
        })),
    )
    .with_result(fixture.value(1, vec![4])?);
    let module = high_module(DomainDialect::Language, vec![op]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::RegisteredSemantics,
            Location::Op(OpId::new(1)),
            RefusalKind::UnregisteredCustom {
                family: CustomFamily::BackendOperation,
                id: Box::new(id),
            },
        ),
    ))
});

case_fn!(reject_custom_version_mismatch, {
    let fixture = Fixture::new()?;
    // `kv-at-rest` is registered at version 1 by the fixture. This is the same namespace, the same
    // name and the same schema, at a version nobody registered.
    let id = RegisteredSemanticId::new(
        namespace()?,
        semantic_name("kv-at-rest")?,
        SemanticVersion::new(2),
        content_hash("custom-schema")?,
    );
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::PositionEncoding(LayeredPositionEncoding {
            encoding: PositionEncodingSpec::Custom(CustomPositionEncodingId::new(id.clone())),
            layers: LayerAssignment::AllLayers,
        }),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::RegisteredSemantics,
            Location::Op(OpId::new(1)),
            RefusalKind::CustomVersionMismatch {
                family: CustomFamily::PositionEncoding,
                id: Box::new(id),
            },
        ),
    ))
});

case_fn!(reject_custom_without_lowering, {
    let mut fixture = Fixture::new()?;
    let mut declaration = OperationDeclaration::new(
        namespace()?,
        semantic_name("opaque")?,
        SemanticVersion::new(1),
        DialectLevel::Core,
    );
    declaration.schema_hash = Some(content_hash("operation-schema")?);
    declaration.signature = Some(OperationSignature {
        operands: Vec::new(),
        results: vec![OperandConstraint::unconstrained()],
        shape_relation: ShapeRelation::Unconstrained,
    });
    declaration.effects = Some(EffectDeclaration {
        mutates_state: false,
        communicates: false,
        consumes_rng: false,
        may_fail: false,
    });
    declaration.custom = Some(CustomOperationElements {
        verifier: Some(content_hash("opaque/verifier")?),
        reference: Some(content_hash("opaque/reference")?),
        serialization: Some(content_hash("opaque/serialization")?),
    });
    // Everything the architecture asks for except a way to reach anything that executes.
    declaration.realizations = Vec::new();
    Ok(match fixture.registry.register_operation(declaration) {
        Ok(_) => CaseOutcome::Accepted,
        Err(refusal) => CaseOutcome::Refused {
            produced: RefusalSet::one(refusal),
            expected: Box::new(Refusal::at(
                CheckClass::RegisteredSemantics,
                Location::Specification,
                RefusalKind::IncompleteOperationSemantics {
                    missing: MissingOperationElement::Realization,
                },
            )),
        },
    })
});

// ---- dialect legality --------------------------------------------------------------------------------------

case_fn!(reject_high_op_without_decomposition, {
    let fixture = Fixture::new()?;
    let module = high_module(
        DomainDialect::Language,
        vec![
            high_op(
                1,
                fixture.operation("high-native-elsewhere")?,
                DomainDialect::Language,
                None,
            )
            .with_result(fixture.value(1, vec![4])?),
        ],
    );
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::NoRealizationForTarget {
                backend: backend()?,
            },
        ),
    ))
});

fn state_schema(name: &str) -> Result<StateSchemaRef, Refusal> {
    Ok(StateSchemaRef {
        schema: RegisteredSemanticId::new(
            namespace()?,
            semantic_name(name)?,
            SemanticVersion::new(1),
            content_hash("state-schema")?,
        ),
        version: SemanticVersion::new(1),
    })
}

fn semantic_id(name: &str) -> Result<RegisteredSemanticId, Refusal> {
    Ok(RegisteredSemanticId::new(
        namespace()?,
        semantic_name(name)?,
        SemanticVersion::new(1),
        content_hash("semantics")?,
    ))
}

fn indexed_sparse(fixture: &Fixture) -> Result<Module, Refusal> {
    high_spec_module(
        fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::AttentionMemory(AttentionMemorySpec::IndexedSparse(
            IndexedSparseAttentionSpec {
                index: AttentionIndexSpec {
                    builder: semantic_id("index-builder")?,
                    version: SemanticVersion::new(1),
                },
                top_k: 64,
                tie_break: DeterministicTieBreak::LowestIndex,
                state_schema: state_schema("indexed-kv")?,
                numeric_contract: NumericContractRef::new(content_hash("indexed-contract")?),
            },
        )),
    )
}

case_fn!(reject_indexed_sparse_lowered_to_dense, {
    let fixture = Fixture::new()?;
    let source = indexed_sparse(&fixture)?;
    let verified = match verify(&source, &fixture.context()) {
        Ok(verified) => verified,
        Err(produced) => {
            return Ok(CaseOutcome::Refused {
                produced,
                expected: Box::new(Refusal::at(
                    CheckClass::DialectLegality,
                    Location::Module,
                    RefusalKind::IndexedSparseLoweredToDense {
                        defect: IndexedSparseDefect::NoPlanTransform,
                    },
                )),
            });
        }
    };
    let lowered = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::AttentionMemory(AttentionMemorySpec::DenseKv(DenseKvSpec {
            query_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            window: AttentionWindow::Full,
        })),
    )?;
    let witness = LoweringWitness::new(vec![LoweringStep {
        source: OpId::new(1),
        results: [OpId::new(1)].into_iter().collect(),
        transform: PlanTransform::Decomposition,
    }])?;
    Ok(
        match verify_lowering(&verified, &lowered, &witness, &fixture.context()) {
            Ok(_) => CaseOutcome::Accepted,
            Err(produced) => CaseOutcome::Refused {
                produced,
                expected: Box::new(Refusal::at(
                    CheckClass::DialectLegality,
                    Location::Op(OpId::new(1)),
                    RefusalKind::IndexedSparseLoweredToDense {
                        defect: IndexedSparseDefect::NoPlanTransform,
                    },
                )),
            },
        },
    )
});

fn linear_recurrence(
    chunk_equivalence: Option<ChunkEquivalenceContract>,
) -> Result<LinearRecurrentAttentionSpec, Refusal> {
    Ok(LinearRecurrentAttentionSpec {
        recurrence: RecurrenceSpec {
            state_dim: 128,
            decay: semantic_id("decay")?,
        },
        convolution: Some(ConvolutionStateSpec {
            kernel_width: 4,
            channels: 128,
            schema: state_schema("conv-state")?,
        }),
        gating: GatingSpec {
            gate: semantic_id("gate")?,
        },
        state_layout: RecurrentStateLayout {
            rows: 128,
            columns: 128,
            schema: state_schema("recurrent-state")?,
        },
        chunk_equivalence,
    })
}

case_fn!(reject_linear_recurrent_without_chunk_equivalence, {
    let fixture = Fixture::new()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::LinearRecurrentAttention(Box::new(linear_recurrence(None)?)),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::LinearRecurrentWithoutChunkEquivalence,
        ),
    ))
});

case_fn!(reject_gated_delta_net_without_chunk_equivalence, {
    let fixture = Fixture::new()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::GatedDeltaNet(Box::new(tenta_ir::GatedDeltaNetSpec {
            linear_attention: linear_recurrence(None)?,
            normalization: NormalizationSpec {
                normalization: semantic_id("rms-norm")?,
            },
            update_rule: DeltaUpdateRule {
                rule: semantic_id("delta-rule")?,
            },
        })),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::LinearRecurrentWithoutChunkEquivalence,
        ),
    ))
});

fn routing(
    tie_break: Option<DeterministicTieBreak>,
    overflow: Option<ExpertOverflowPolicy>,
) -> Result<MoERoutingSpec, Refusal> {
    Ok(MoERoutingSpec {
        score: RouterScoreFunction {
            score: semantic_id("router-score")?,
        },
        selection: ExpertSelectionSpec::new(8, Some(4))?,
        normalization: RouterNormalization {
            normalization: semantic_id("router-normalization")?,
        },
        shared_experts: BTreeSet::new(),
        capacity: ExpertCapacityPolicy::Factor {
            numerator: 5,
            denominator: 4,
        },
        overflow,
        tie_break,
    })
}

case_fn!(reject_moe_without_deterministic_tie_break, {
    let fixture = Fixture::new()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::MoERouting(Box::new(routing(None, Some(ExpertOverflowPolicy::Drop))?)),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::MoERoutingWithoutTieBreak,
        ),
    ))
});

case_fn!(reject_moe_without_overflow_policy, {
    let fixture = Fixture::new()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::MoERouting(Box::new(routing(
            Some(DeterministicTieBreak::LowestIndex),
            None,
        )?)),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::MoERoutingWithoutOverflowPolicy,
        ),
    ))
});

fn stage(kind: OutputTransformStageKind, name: &str) -> Result<OutputTransformStage, Refusal> {
    Ok(OutputTransformStage {
        kind,
        transform: semantic_id(name)?,
    })
}

case_fn!(reject_output_pipeline_without_ordering_version, {
    let fixture = Fixture::new()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::OutputTransforms(Box::new(ModelOutputTransformPipeline {
            stages: vec![stage(OutputTransformStageKind::LogitScale, "logit-scale")?],
            ordering_version: None,
        })),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::OutputPipelineWithoutOrderingVersion,
        ),
    ))
});

case_fn!(reject_output_pipeline_stage_order, {
    let fixture = Fixture::new()?;
    let version = OutputTransformOrderingVersion::new(1);
    let found = vec![
        OutputTransformStageKind::Softcap,
        OutputTransformStageKind::LogitScale,
    ];
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::OutputTransforms(Box::new(ModelOutputTransformPipeline {
            stages: vec![
                stage(OutputTransformStageKind::Softcap, "softcap")?,
                stage(OutputTransformStageKind::LogitScale, "logit-scale")?,
            ],
            ordering_version: Some(version),
        })),
    )?;
    let expected_order = version.canonical_order().unwrap_or(&[]).to_vec();
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::OutputPipelineOrderMismatch {
                expected: expected_order,
                found,
            },
        ),
    ))
});

case_fn!(reject_multimodal_placeholder_mismatch, {
    let fixture = Fixture::new()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Multimodal,
        "high-multimodal",
        HighSemanticSpec::MultimodalSequenceAssembly(Box::new(MultimodalSequenceAssemblySpec {
            modalities: vec![
                ModalityInputContract {
                    modality: semantic_name("image")?,
                    encoder: semantic_id("image-encoder")?,
                },
                ModalityInputContract {
                    modality: semantic_name("audio")?,
                    encoder: semantic_id("audio-encoder")?,
                },
            ],
            placeholders: vec![PlaceholderContract {
                modality: semantic_name("image")?,
                token: 151_655,
            }],
            patch_layout: PatchLayoutSpec::new(vec![14, 14])?,
            spatial_merge: None,
            temporal_mapping: None,
            position_mapping: PositionAxisMapping::new(
                [(
                    AxisName::new("time").map_err(tensor_refusal)?,
                    semantic_name("temporal")?,
                )]
                .into_iter()
                .collect(),
            )?,
        })),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::MultimodalPlaceholderMismatch {
                modalities: 2,
                placeholders: 1,
            },
        ),
    ))
});

case_fn!(reject_cross_attention_unversioned_encoder_state, {
    let fixture = Fixture::new()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::CrossAttention(Box::new(CrossAttentionSpec {
            source: EncoderOutputStateSchema {
                schema: semantic_id("encoder-output")?,
                version: None,
            },
            projection: CrossAttentionProjectionSpec {
                projection: semantic_id("cross-kv")?,
            },
            cache: CrossAttentionCachePolicy::Recompute,
            masking: CrossAttentionMaskSpec::Full,
        })),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::CrossAttentionEncoderStateUnversioned,
        ),
    ))
});

case_fn!(reject_position_sections_do_not_match_axes, {
    let fixture = Fixture::new()?;
    let rotary = RotaryPositionSpec::new(
        128,
        1_000_000.0,
        RotaryInterleave::Halved,
        32_768,
        PositionScaling::None,
    )?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::PositionEncoding(LayeredPositionEncoding {
            encoding: PositionEncodingSpec::MultiAxisRotary(
                tenta_ir::MultiAxisRotaryPositionSpec {
                    rotary,
                    // Both sections are declared and both are mapped, so the only defect left is
                    // the third axis pointing at a section nobody declared. A case that produced
                    // two refusals would be testing two things.
                    sections: vec![
                        tenta_ir::PositionSection::new(semantic_name("temporal")?, 16)?,
                        tenta_ir::PositionSection::new(semantic_name("spatial")?, 48)?,
                    ],
                    axis_mapping: PositionAxisMapping::new(
                        [
                            (
                                AxisName::new("time").map_err(tensor_refusal)?,
                                semantic_name("temporal")?,
                            ),
                            (
                                AxisName::new("height").map_err(tensor_refusal)?,
                                semantic_name("spatial")?,
                            ),
                            (
                                AxisName::new("width").map_err(tensor_refusal)?,
                                semantic_name("undeclared")?,
                            ),
                        ]
                        .into_iter()
                        .collect(),
                    )?,
                },
            ),
            layers: LayerAssignment::AllLayers,
        }),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::PositionSectionMismatch {
                defect: tenta_ir::PositionSectionDefect::UnknownSection(semantic_name(
                    "undeclared",
                )?),
            },
        ),
    ))
});

case_fn!(reject_operation_outside_its_dialect, {
    let fixture = Fixture::new()?;
    let module = core_module(vec![
        Op::new(
            OpId::new(1),
            fixture.operation("mid")?,
            OperationPayload::Mid(Box::new(MidDecisions {
                fusion: FusionBoundary::Barrier,
                materialization: Materialization::Cache,
                placement: None,
                quantization: None,
            })),
        )
        .with_result(fixture.value(1, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::OperationNotInDialect {
                expected: DialectLevel::Core,
                found: DialectLevel::Mid,
            },
        ),
    ))
});

case_fn!(reject_target_operation_from_another_family, {
    let fixture = Fixture::new()?;
    let module = Module {
        body: Region::new(RegionId::new(0)).with_ops(vec![
            Op::new(
                OpId::new(1),
                fixture.operation("target-op")?,
                OperationPayload::Target(TargetPayload {
                    family: TargetDialect::GpuSimt,
                }),
            )
            .with_result(fixture.value(1, vec![4])?),
        ]),
        ..Module::empty(Dialect::Target(TargetDialect::CpuVector))
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::OperationNotInTargetFamily {
                expected: TargetDialect::CpuVector,
                found: TargetDialect::GpuSimt,
            },
        ),
    ))
});

case_fn!(reject_placement_outside_target_profile, {
    let fixture = Fixture::new()?;
    let elsewhere = DeviceId::new(99).map_err(core_refusal)?;
    let module = Module {
        body: Region::new(RegionId::new(0)).with_ops(vec![
            Op::new(
                OpId::new(1),
                fixture.operation("mid")?,
                OperationPayload::Mid(Box::new(MidDecisions {
                    fusion: FusionBoundary::Barrier,
                    materialization: Materialization::Cache,
                    placement: Some(tenta_ir::PlacementHint { device: elsewhere }),
                    quantization: None,
                })),
            )
            .with_result(fixture.value(1, vec![4])?),
        ]),
        ..Module::empty(Dialect::Mid)
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::PlacementOutsideTargetProfile {
                expected: fixture.target.device(),
                found: elsewhere,
            },
        ),
    ))
});

// ---- semantic preservation ------------------------------------------------------------------------------------

case_fn!(reject_lowering_that_drops_effect, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    let source = core_module(vec![
        core_op(1, fixture.operation("state-write")?, CorePayload::Tensor)
            .with_result(fixture.value(1, vec![4])?)
            .with_effects(EffectSet::pure().with_write(ResourceRef::State(slot))),
    ]);
    let verified = match verify(&source, &fixture.context()) {
        Ok(verified) => verified,
        Err(produced) => {
            return Ok(CaseOutcome::Refused {
                produced,
                expected: Box::new(Refusal::at(
                    CheckClass::SemanticPreservation,
                    Location::Module,
                    RefusalKind::LoweringDroppedEffect {
                        source: OpId::new(1),
                        missing: MissingEffect::Write(ResourceRef::State(slot)),
                    },
                )),
            });
        }
    };
    let lowered = core_module(vec![
        core_op(1, fixture.operation("source")?, CorePayload::Tensor)
            .with_result(fixture.value(1, vec![4])?),
    ]);
    let witness = LoweringWitness::new(vec![LoweringStep {
        source: OpId::new(1),
        results: [OpId::new(1)].into_iter().collect(),
        transform: PlanTransform::Decomposition,
    }])?;
    Ok(
        match verify_lowering(&verified, &lowered, &witness, &fixture.context()) {
            Ok(_) => CaseOutcome::Accepted,
            Err(produced) => CaseOutcome::Refused {
                produced,
                expected: Box::new(Refusal::at(
                    CheckClass::SemanticPreservation,
                    Location::Op(OpId::new(1)),
                    RefusalKind::LoweringDroppedEffect {
                        source: OpId::new(1),
                        missing: MissingEffect::Write(ResourceRef::State(slot)),
                    },
                )),
            },
        },
    )
});

case_fn!(reject_lowering_witness_incomplete, {
    let fixture = Fixture::new()?;
    let source = core_module(vec![
        core_op(1, fixture.operation("source")?, CorePayload::Tensor)
            .with_result(fixture.value(1, vec![4])?),
    ]);
    let verified = match verify(&source, &fixture.context()) {
        Ok(verified) => verified,
        Err(produced) => {
            return Ok(CaseOutcome::Refused {
                produced,
                expected: Box::new(Refusal::at(
                    CheckClass::SemanticPreservation,
                    Location::Module,
                    RefusalKind::LoweringWitnessIncomplete {
                        source: OpId::new(1),
                    },
                )),
            });
        }
    };
    let lowered = source.clone();
    let witness = LoweringWitness::new(Vec::new())?;
    Ok(
        match verify_lowering(&verified, &lowered, &witness, &fixture.context()) {
            Ok(_) => CaseOutcome::Accepted,
            Err(produced) => CaseOutcome::Refused {
                produced,
                expected: Box::new(Refusal::at(
                    CheckClass::SemanticPreservation,
                    Location::Op(OpId::new(1)),
                    RefusalKind::LoweringWitnessIncomplete {
                        source: OpId::new(1),
                    },
                )),
            },
        },
    )
});

// ---- graph bounds ----------------------------------------------------------------------------------------------

case_fn!(reject_oversized_graph, {
    let fixture = Fixture::new()?.with_limits(GraphLimits::new(1, 1024, 64, 8)?);
    let source = fixture.operation("source")?;
    let module = core_module(vec![
        core_op(1, source.clone(), CorePayload::Tensor).with_result(fixture.value(1, vec![4])?),
        core_op(2, source, CorePayload::Tensor).with_result(fixture.value(2, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::GraphBounds,
            Location::Module,
            RefusalKind::OperationLimitExceeded { limit: 1, found: 2 },
        ),
    ))
});

case_fn!(reject_region_depth_limit, {
    let fixture = Fixture::new()?.with_limits(GraphLimits::new(64, 1024, 64, 1)?);
    let source = fixture.operation("source")?;
    let deepest = Region::new(RegionId::new(2)).with_ops(vec![
        core_op(3, source.clone(), CorePayload::Tensor).with_result(fixture.value(3, vec![4])?),
    ]);
    let mut middle_op =
        core_op(2, source.clone(), CorePayload::Tensor).with_result(fixture.value(2, vec![4])?);
    middle_op.regions.push(deepest);
    let middle = Region::new(RegionId::new(1)).with_ops(vec![middle_op]);
    let mut outer = core_op(1, source, CorePayload::Tensor).with_result(fixture.value(1, vec![4])?);
    outer.regions.push(middle);
    let module = core_module(vec![outer]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::GraphBounds,
            Location::Region(RegionId::new(2)),
            RefusalKind::RegionDepthLimitExceeded { limit: 1, found: 2 },
        ),
    ))
});

// =================================================================================================
// The graphs that must stay accepted
// =================================================================================================

/// The other half of the corpus.
///
/// Every entry here is a graph the verifier has to let through. Without them the whole rejection
/// corpus is satisfied by a verifier that says no to everything, which is the failure mode the
/// card names first.
pub(super) const ACCEPTED: &[AcceptedReference] = &[
    AcceptedReference {
        name: "accepts_p01_decode_layer",
        summary: "the P01 decode layer — embedding, norm, projection, rotary, KV append, \
                  residual, gated MLP, logits — written in the Core dialect",
        run: accepts_p01_decode_layer,
    },
    AcceptedReference {
        name: "accepts_high_language_model",
        summary: "a High language module carrying rotary, dense KV, a complete MoE routing, a \
                  linear recurrence with a chunk contract, versioned cross attention and an \
                  in-order output pipeline",
        run: accepts_high_language_model,
    },
    AcceptedReference {
        name: "accepts_every_position_and_memory_variant",
        summary: "one operation per position-encoding and attention-memory variant chapter 9.1 \
                  names, so no variant enters the crate without being verified at least once",
        run: accepts_every_position_and_memory_variant,
    },
    AcceptedReference {
        name: "accepts_high_multimodal_assembly",
        summary: "a multimodal assembly whose placeholders match its modalities",
        run: accepts_high_multimodal_assembly,
    },
    AcceptedReference {
        name: "accepts_mid_module",
        summary: "a Mid module caching a pure operation and placing it on the profile's device",
        run: accepts_mid_module,
    },
    AcceptedReference {
        name: "accepts_target_module",
        summary: "a CPU vector module in the family the profile declares",
        run: accepts_target_module,
    },
    AcceptedReference {
        name: "accepts_mid_schedulable_region",
        summary: "a Mid operation declared a schedulable region whose body neither communicates \
                  nor may fail",
        run: accepts_mid_schedulable_region,
    },
    AcceptedReference {
        name: "accepts_explicit_transcode",
        summary: "a state slot read in another encoding after an explicit transcode edge",
        run: accepts_explicit_transcode,
    },
];

macro_rules! accepted_fn {
    ($name:ident, $body:expr) => {
        fn $name() -> AcceptanceOutcome {
            fn inner() -> Result<AcceptanceOutcome, Refusal> {
                $body
            }
            match inner() {
                Ok(outcome) => outcome,
                Err(refusal) => AcceptanceOutcome::Unbuildable(Box::new(refusal)),
            }
        }
    };
}

fn accepted(module: &Module, fixture: &Fixture) -> AcceptanceOutcome {
    match verify(module, &fixture.context()) {
        Ok(_) => AcceptanceOutcome::Accepted,
        Err(refusals) => AcceptanceOutcome::Refused(refusals),
    }
}

accepted_fn!(accepts_p01_decode_layer, {
    let fixture = Fixture::new()?;
    let unary = fixture.operation("unary")?;
    let slot = StateSlot::new(1);
    let hidden = vec![1, 4096];
    let ops = vec![
        core_op(1, fixture.operation("source")?, CorePayload::Tensor)
            .with_result(fixture.value(1, hidden.clone())?),
        core_op(2, unary.clone(), CorePayload::Tensor)
            .with_operands(vec![ValueId::new(1)])
            .with_result(fixture.value(2, hidden.clone())?),
        core_op(3, unary.clone(), CorePayload::Tensor)
            .with_operands(vec![ValueId::new(2)])
            .with_result(fixture.value(3, hidden.clone())?),
        core_op(4, unary.clone(), CorePayload::Tensor)
            .with_operands(vec![ValueId::new(3)])
            .with_result(fixture.value(4, hidden.clone())?),
        core_op(
            5,
            fixture.operation("state-append")?,
            CorePayload::StateAccess(StateAccessContract::new(
                slot,
                StateAccessOperation::Append,
                StateEncodingPhase::InUse,
                fixture.encoding_in_use.clone(),
            )),
        )
        .with_operands(vec![ValueId::new(4)])
        .with_result(fixture.value(5, hidden.clone())?)
        .with_effects(
            EffectSet::pure()
                .with_write(ResourceRef::State(slot))
                .with_allocation(tenta_ir::ResourceClass::DeviceMemory),
        ),
        core_op(6, fixture.operation("binary-equal")?, CorePayload::Tensor)
            .with_operands(vec![ValueId::new(1), ValueId::new(5)])
            .with_result(fixture.value(6, hidden.clone())?),
        core_op(7, unary.clone(), CorePayload::Tensor)
            .with_operands(vec![ValueId::new(6)])
            .with_result(fixture.value(7, hidden)?),
        core_op(8, unary, CorePayload::Tensor)
            .with_operands(vec![ValueId::new(7)])
            .with_result(fixture.value(8, vec![1, 32_000])?),
    ];
    let module = Module {
        state: vec![StateRepresentation::new(
            slot,
            StateEncodingPhase::InUse,
            fixture.encoding_in_use.clone(),
        )],
        ..core_module(ops)
    };
    Ok(accepted(&module, &fixture))
});

accepted_fn!(accepts_high_language_model, {
    let fixture = Fixture::new()?;
    let high = fixture.operation("high")?;
    let rotary = RotaryPositionSpec::new(
        128,
        500_000.0,
        RotaryInterleave::Halved,
        32_768,
        PositionScaling::Linear { factor: 4.0 },
    )?;
    let specs = vec![
        HighSemanticSpec::PositionEncoding(LayeredPositionEncoding {
            encoding: PositionEncodingSpec::Rotary(rotary),
            layers: LayerAssignment::AllLayers,
        }),
        HighSemanticSpec::AttentionMemory(AttentionMemorySpec::DenseKv(DenseKvSpec {
            query_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            window: AttentionWindow::Sliding { width: 4096 },
        })),
        HighSemanticSpec::MoERouting(Box::new(routing(
            Some(DeterministicTieBreak::HighestScoreThenLowestIndex),
            Some(ExpertOverflowPolicy::RouteToShared),
        )?)),
        HighSemanticSpec::LinearRecurrentAttention(Box::new(linear_recurrence(Some(
            ChunkEquivalenceContract::BitExact,
        ))?)),
        HighSemanticSpec::CrossAttention(Box::new(CrossAttentionSpec {
            source: EncoderOutputStateSchema {
                schema: semantic_id("encoder-output")?,
                version: Some(SemanticVersion::new(3)),
            },
            projection: CrossAttentionProjectionSpec {
                projection: semantic_id("cross-kv")?,
            },
            cache: CrossAttentionCachePolicy::Recompute,
            masking: CrossAttentionMaskSpec::Full,
        })),
        HighSemanticSpec::OutputTransforms(Box::new(ModelOutputTransformPipeline {
            stages: vec![
                stage(OutputTransformStageKind::LogitScale, "logit-scale")?,
                stage(OutputTransformStageKind::Softcap, "softcap")?,
                stage(
                    OutputTransformStageKind::MaskingAndSuppression,
                    "suppression",
                )?,
                stage(OutputTransformStageKind::Processor, "repetition-penalty")?,
                stage(OutputTransformStageKind::Final, "temperature")?,
            ],
            ordering_version: Some(OutputTransformOrderingVersion::new(1)),
        })),
    ];
    let mut ops = Vec::new();
    for (index, spec) in specs.into_iter().enumerate() {
        let id = u32::try_from(index).unwrap_or(0).saturating_add(1);
        ops.push(
            high_op(id, high.clone(), DomainDialect::Language, Some(spec))
                .with_result(fixture.value(id, vec![4])?),
        );
    }
    let module = high_module(DomainDialect::Language, ops);
    Ok(accepted(&module, &fixture))
});

accepted_fn!(accepts_every_position_and_memory_variant, {
    let fixture = Fixture::new()?;
    let high = fixture.operation("high")?;
    let rotary = |scaling| {
        RotaryPositionSpec::new(128, 10_000.0, RotaryInterleave::Interleaved, 8_192, scaling)
    };
    let layered = |encoding, layers| {
        HighSemanticSpec::PositionEncoding(LayeredPositionEncoding { encoding, layers })
    };
    let specs = vec![
        layered(
            PositionEncodingSpec::PartialRotary(tenta_ir::PartialRotaryPositionSpec {
                rotary: rotary(PositionScaling::Ntk { factor: 2.0 })?,
                fraction: tenta_ir::PartialRotaryFraction::new(1, 2)?,
            }),
            LayerAssignment::layers([0, 1, 2].into_iter().collect())?,
        ),
        layered(
            PositionEncodingSpec::Yarn(tenta_ir::YarnPositionSpec {
                rotary: rotary(PositionScaling::None)?,
                factor: 8.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: 0.1,
            }),
            LayerAssignment::AllLayers,
        ),
        layered(
            PositionEncodingSpec::Relative(tenta_ir::RelativePositionSpec {
                buckets: 32,
                max_distance: 128,
            }),
            LayerAssignment::AllLayers,
        ),
        layered(PositionEncodingSpec::None, LayerAssignment::AllLayers),
        layered(
            PositionEncodingSpec::MultiAxisRotary(tenta_ir::MultiAxisRotaryPositionSpec {
                rotary: rotary(PositionScaling::None)?,
                sections: vec![tenta_ir::PositionSection::new(
                    semantic_name("temporal")?,
                    16,
                )?],
                axis_mapping: PositionAxisMapping::new(
                    [(
                        AxisName::new("time").map_err(tensor_refusal)?,
                        semantic_name("temporal")?,
                    )]
                    .into_iter()
                    .collect(),
                )?,
            }),
            LayerAssignment::AllLayers,
        ),
        HighSemanticSpec::AttentionMemory(AttentionMemorySpec::LatentCompressed(
            tenta_ir::LatentCompressedAttentionSpec {
                latent_dim: 512,
                projection: semantic_id("latent-projection")?,
                state_schema: state_schema("latent-kv")?,
            },
        )),
        HighSemanticSpec::AttentionMemory(AttentionMemorySpec::Compressive(
            tenta_ir::CompressiveAttentionSpec {
                window: AttentionWindow::Sliding { width: 1024 },
                compressor: semantic_id("compressor")?,
                state_schema: state_schema("compressive-kv")?,
            },
        )),
        HighSemanticSpec::LinearRecurrentAttention(Box::new(linear_recurrence(Some(
            ChunkEquivalenceContract::WithinTolerance(tenta_quant::ErrorTolerance::Bounded {
                absolute: Some(1e-4),
                relative: None,
                ulp: None,
            }),
        ))?)),
        HighSemanticSpec::CrossAttention(Box::new(CrossAttentionSpec {
            source: EncoderOutputStateSchema {
                schema: semantic_id("encoder-output")?,
                version: Some(SemanticVersion::new(1)),
            },
            projection: CrossAttentionProjectionSpec {
                projection: semantic_id("cross-kv")?,
            },
            cache: CrossAttentionCachePolicy::Recompute,
            masking: CrossAttentionMaskSpec::PaddedEncoderLengths,
        })),
        HighSemanticSpec::MoERouting(Box::new(MoERoutingSpec {
            capacity: ExpertCapacityPolicy::Unbounded,
            shared_experts: [tenta_ir::ExpertId::new(0)].into_iter().collect(),
            ..routing(
                Some(DeterministicTieBreak::LowestIndex),
                Some(ExpertOverflowPolicy::Fail),
            )?
        })),
    ];
    let mut ops = Vec::new();
    for (index, spec) in specs.into_iter().enumerate() {
        let id = u32::try_from(index).unwrap_or(0).saturating_add(1);
        ops.push(
            high_op(id, high.clone(), DomainDialect::Language, Some(spec))
                .with_result(fixture.value(id, vec![4])?),
        );
    }
    Ok(accepted(
        &high_module(DomainDialect::Language, ops),
        &fixture,
    ))
});

accepted_fn!(accepts_high_multimodal_assembly, {
    let fixture = Fixture::new()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Multimodal,
        "high-multimodal",
        HighSemanticSpec::MultimodalSequenceAssembly(Box::new(MultimodalSequenceAssemblySpec {
            modalities: vec![ModalityInputContract {
                modality: semantic_name("image")?,
                encoder: semantic_id("image-encoder")?,
            }],
            placeholders: vec![PlaceholderContract {
                modality: semantic_name("image")?,
                token: 151_655,
            }],
            patch_layout: PatchLayoutSpec::new(vec![14, 14])?,
            spatial_merge: Some(tenta_ir::SpatialMergeSpec { factor: 2 }),
            temporal_mapping: Some(tenta_ir::TemporalAxisSpec {
                axis: AxisName::new("time").map_err(tensor_refusal)?,
                stride: 2,
            }),
            position_mapping: PositionAxisMapping::new(
                [(
                    AxisName::new("height").map_err(tensor_refusal)?,
                    semantic_name("spatial")?,
                )]
                .into_iter()
                .collect(),
            )?,
        })),
    )?;
    Ok(accepted(&module, &fixture))
});

accepted_fn!(accepts_mid_module, {
    let fixture = Fixture::new()?;
    let module = Module {
        body: Region::new(RegionId::new(0)).with_ops(vec![
            Op::new(
                OpId::new(1),
                fixture.operation("mid")?,
                OperationPayload::Mid(Box::new(MidDecisions {
                    fusion: FusionBoundary::Fusable,
                    materialization: Materialization::Recompute,
                    placement: Some(tenta_ir::PlacementHint {
                        device: fixture.target.device(),
                    }),
                    quantization: Some(semantic_id("q4-k")?),
                })),
            )
            .with_result(fixture.value(1, vec![4])?),
        ]),
        ..Module::empty(Dialect::Mid)
    };
    Ok(accepted(&module, &fixture))
});

accepted_fn!(accepts_target_module, {
    let fixture = Fixture::new()?;
    let module = Module {
        body: Region::new(RegionId::new(0)).with_ops(vec![
            Op::new(
                OpId::new(1),
                fixture.operation("target-op")?,
                OperationPayload::Target(TargetPayload {
                    family: TargetDialect::CpuVector,
                }),
            )
            .with_result(fixture.value(1, vec![4])?),
        ]),
        ..Module::empty(Dialect::Target(TargetDialect::CpuVector))
    };
    Ok(accepted(&module, &fixture))
});

accepted_fn!(accepts_explicit_transcode, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    let module = Module {
        state: vec![StateRepresentation::new(
            slot,
            StateEncodingPhase::AtRest,
            fixture.encoding_at_rest.clone(),
        )],
        ..core_module(vec![
            transcode_op(
                1,
                fixture.operation("source")?,
                tenta_ir::StateTranscode::new(
                    slot,
                    tenta_ir::StateRepresentationPoint {
                        phase: StateEncodingPhase::AtRest,
                        encoding: fixture.encoding_at_rest.clone(),
                    },
                    tenta_ir::StateRepresentationPoint {
                        phase: StateEncodingPhase::InUse,
                        encoding: fixture.encoding_in_use.clone(),
                    },
                ),
            )?
            .with_result(fixture.value(1, vec![4])?),
            core_op(
                2,
                fixture.operation("state-append")?,
                CorePayload::StateAccess(StateAccessContract::new(
                    slot,
                    StateAccessOperation::Append,
                    StateEncodingPhase::InUse,
                    fixture.encoding_in_use.clone(),
                )),
            )
            .with_operands(vec![ValueId::new(1)])
            .with_result(fixture.value(2, vec![4])?)
            .with_effects(EffectSet::pure().with_write(ResourceRef::State(slot))),
        ])
    };
    Ok(accepted(&module, &fixture))
});

// =================================================================================================
// The remaining checks, one case each, so that no rule the verifier implements is untested
// =================================================================================================

case_fn!(reject_undefined_value, {
    let fixture = Fixture::new()?;
    let module = core_module(vec![
        core_op(1, fixture.operation("unary")?, CorePayload::Tensor)
            .with_operands(vec![ValueId::new(42)])
            .with_result(fixture.value(1, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::ValueDominanceAndSsa,
            Location::Op(OpId::new(1)),
            RefusalKind::UndefinedValue {
                value: ValueId::new(42),
            },
        ),
    ))
});

case_fn!(reject_operand_count_mismatch, {
    let fixture = Fixture::new()?;
    let module = core_module(vec![
        core_op(1, fixture.operation("unary")?, CorePayload::Tensor)
            .with_result(fixture.value(1, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::TypesShapesLayouts,
            Location::Op(OpId::new(1)),
            RefusalKind::OperandCountMismatch {
                expected: 1,
                found: 0,
            },
        ),
    ))
});

case_fn!(reject_result_count_mismatch, {
    let fixture = Fixture::new()?;
    let module = core_module(vec![core_op(
        1,
        fixture.operation("source")?,
        CorePayload::Tensor,
    )]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::TypesShapesLayouts,
            Location::Op(OpId::new(1)),
            RefusalKind::ResultCountMismatch {
                expected: 1,
                found: 0,
            },
        ),
    ))
});

case_fn!(reject_shard_axis_out_of_range, {
    let fixture = Fixture::new()?;
    let mut op = core_op(1, fixture.operation("source")?, CorePayload::Tensor)
        .with_result(fixture.value(1, vec![4])?);
    op.sharding = Some(ShardingSpec::new(3, 2)?);
    Ok(refused(
        &core_module(vec![op]),
        &fixture,
        Refusal::at(
            CheckClass::ShardingAndCollectives,
            Location::Op(OpId::new(1)),
            RefusalKind::ShardAxisOutOfRange { axis: 3, rank: 1 },
        ),
    ))
});

case_fn!(reject_sharded_dynamic_axis, {
    let fixture = Fixture::new()?;
    let value_type = ValueType::new(
        TensorTypeDraft {
            shape: ShapeExpr::Symbolic(vec![DimExpr::Symbolic(
                DimSymbol::new("seq").map_err(tensor_refusal)?,
            )]),
            element: fixture.f32_element.clone(),
            logical_layout: layout(1)?,
            sparsity: None,
        },
        fixture.registry.numeric(),
    )?;
    let class = tenta_tensor::ShapeClassId::new("decode").map_err(numeric_refusal)?;
    let mut op = core_op(1, fixture.operation("source")?, CorePayload::Tensor)
        .with_result(Value::new(ValueId::new(1), value_type).in_shape_class(class));
    op.sharding = Some(ShardingSpec::new(0, 2)?);
    Ok(refused(
        &core_module(vec![op]),
        &fixture,
        Refusal::at(
            CheckClass::ShardingAndCollectives,
            Location::Op(OpId::new(1)),
            RefusalKind::ShardedDynamicAxis { axis: 0 },
        ),
    ))
});

case_fn!(reject_unknown_communicator, {
    let fixture = Fixture::new()?;
    let communicator = CommunicatorId::new(9);
    let module = core_module(vec![
        core_op(
            1,
            fixture.operation("collective")?,
            CorePayload::Collective(CollectiveParticipation {
                communicator,
                participants: [ParticipantId::new(1)].into_iter().collect(),
            }),
        )
        .with_result(fixture.value(1, vec![4])?)
        .with_effects(EffectSet::pure().with_communication()),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::ShardingAndCollectives,
            Location::Op(OpId::new(1)),
            RefusalKind::UnknownCommunicator { communicator },
        ),
    ))
});

case_fn!(reject_unknown_state_slot, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(3);
    let module = core_module(vec![
        core_op(
            1,
            fixture.operation("state-write-silent")?,
            CorePayload::StateAccess(StateAccessContract::new(
                slot,
                StateAccessOperation::Read,
                StateEncodingPhase::InUse,
                fixture.encoding_in_use.clone(),
            )),
        )
        .with_result(fixture.value(1, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::StateRepresentation,
            Location::Op(OpId::new(1)),
            RefusalKind::UnknownStateSlot { slot },
        ),
    ))
});

case_fn!(reject_transcode_source_mismatch, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    let module = Module {
        state: vec![StateRepresentation::new(
            slot,
            StateEncodingPhase::InUse,
            fixture.encoding_in_use.clone(),
        )],
        ..core_module(vec![
            transcode_op(
                1,
                fixture.operation("source")?,
                tenta_ir::StateTranscode::new(
                    slot,
                    tenta_ir::StateRepresentationPoint {
                        phase: StateEncodingPhase::AtRest,
                        encoding: fixture.encoding_at_rest.clone(),
                    },
                    tenta_ir::StateRepresentationPoint {
                        phase: StateEncodingPhase::InUse,
                        encoding: fixture.encoding_in_use.clone(),
                    },
                ),
            )?
            .with_result(fixture.value(1, vec![4])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::StateRepresentation,
            Location::Op(OpId::new(1)),
            RefusalKind::TranscodeSourceMismatch {
                slot,
                declared: Box::new(fixture.encoding_at_rest.clone()),
                actual: Box::new(fixture.encoding_in_use.clone()),
            },
        ),
    ))
});

case_fn!(reject_unknown_dependency_token, {
    let fixture = Fixture::new()?;
    let token = TokenId::new(11);
    let mut op = core_op(1, fixture.operation("source")?, CorePayload::Tensor)
        .with_result(fixture.value(1, vec![4])?);
    op.awaits.insert(token);
    Ok(refused(
        &core_module(vec![op]),
        &fixture,
        Refusal::at(
            CheckClass::AsyncDependencyCompleteness,
            Location::Op(OpId::new(1)),
            RefusalKind::UnknownDependencyToken { token },
        ),
    ))
});

case_fn!(reject_duplicate_completion_token, {
    let fixture = Fixture::new()?;
    let token = TokenId::new(11);
    let source = fixture.operation("async-source")?;
    let mut first =
        core_op(1, source.clone(), CorePayload::Tensor).with_result(fixture.value(1, vec![4])?);
    first.completion = Some(token);
    let mut second =
        core_op(2, source, CorePayload::Tensor).with_result(fixture.value(2, vec![4])?);
    second.completion = Some(token);
    let mut body = Region::new(RegionId::new(0)).with_ops(vec![first, second]);
    body.result_tokens.insert(token);
    let module = Module {
        body,
        ..Module::empty(Dialect::Core)
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::AsyncDependencyCompleteness,
            Location::Op(OpId::new(2)),
            RefusalKind::DuplicateCompletionToken { token },
        ),
    ))
});

case_fn!(reject_unregistered_operation, {
    let fixture = Fixture::new()?;
    let id = unregistered_id()?;
    let module = core_module(vec![
        core_op(1, id.clone(), CorePayload::Tensor).with_result(fixture.value(1, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::RegisteredSemantics,
            Location::Op(OpId::new(1)),
            RefusalKind::UnregisteredOperation { id: Box::new(id) },
        ),
    ))
});

case_fn!(reject_incomplete_operation_semantics, {
    let mut fixture = Fixture::new()?;
    let mut declaration = OperationDeclaration::new(
        namespace()?,
        semantic_name("signatureless")?,
        SemanticVersion::new(1),
        DialectLevel::Core,
    );
    declaration.schema_hash = Some(content_hash("operation-schema")?);
    declaration.effects = Some(EffectDeclaration {
        mutates_state: false,
        communicates: false,
        consumes_rng: false,
        may_fail: false,
    });
    declaration.realizations = vec![OperationRealization {
        target: RealizationTarget::CoreDecomposition,
        rule: content_hash("decomposition/signatureless")?,
    }];
    Ok(match fixture.registry.register_operation(declaration) {
        Ok(_) => CaseOutcome::Accepted,
        Err(refusal) => CaseOutcome::Refused {
            produced: RefusalSet::one(refusal),
            expected: Box::new(Refusal::at(
                CheckClass::RegisteredSemantics,
                Location::Specification,
                RefusalKind::IncompleteOperationSemantics {
                    missing: MissingOperationElement::Signature,
                },
            )),
        },
    })
});

case_fn!(reject_conflicting_operation_semantics, {
    let mut fixture = Fixture::new()?;
    // The same identity `unary` already carries, over a body that says something else.
    let mut declaration = OperationDeclaration::new(
        namespace()?,
        semantic_name("unary")?,
        SemanticVersion::new(1),
        DialectLevel::Core,
    );
    declaration.schema_hash = Some(content_hash("operation-schema")?);
    declaration.signature = Some(OperationSignature {
        operands: vec![
            OperandConstraint::unconstrained(),
            OperandConstraint::unconstrained(),
        ],
        results: vec![OperandConstraint::unconstrained()],
        shape_relation: ShapeRelation::Unconstrained,
    });
    declaration.effects = Some(EffectDeclaration {
        mutates_state: false,
        communicates: false,
        consumes_rng: false,
        may_fail: false,
    });
    declaration.realizations = vec![OperationRealization {
        target: RealizationTarget::CoreDecomposition,
        rule: content_hash("decomposition/unary")?,
    }];
    let id = fixture.operation("unary")?;
    Ok(match fixture.registry.register_operation(declaration) {
        Ok(_) => CaseOutcome::Accepted,
        Err(refusal) => CaseOutcome::Refused {
            produced: RefusalSet::one(refusal),
            expected: Box::new(Refusal::at(
                CheckClass::RegisteredSemantics,
                Location::Registration(Box::new(id)),
                RefusalKind::ConflictingOperationSemantics,
            )),
        },
    })
});

case_fn!(reject_operation_not_in_domain, {
    let fixture = Fixture::new()?;
    let module = high_module(
        DomainDialect::Language,
        vec![
            high_op(1, fixture.operation("high")?, DomainDialect::Vision, None)
                .with_result(fixture.value(1, vec![4])?),
        ],
    );
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::OperationNotInDomain {
                expected: DomainDialect::Language,
                found: DomainDialect::Vision,
            },
        ),
    ))
});

case_fn!(reject_unknown_output_ordering_version, {
    let fixture = Fixture::new()?;
    let version = OutputTransformOrderingVersion::new(9);
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::OutputTransforms(Box::new(ModelOutputTransformPipeline {
            stages: vec![stage(OutputTransformStageKind::LogitScale, "logit-scale")?],
            ordering_version: Some(version),
        })),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::UnknownOutputOrderingVersion { version },
        ),
    ))
});

case_fn!(reject_cross_attention_cache_without_state_write, {
    let fixture = Fixture::new()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::CrossAttention(Box::new(CrossAttentionSpec {
            source: EncoderOutputStateSchema {
                schema: semantic_id("encoder-output")?,
                version: Some(SemanticVersion::new(1)),
            },
            projection: CrossAttentionProjectionSpec {
                projection: semantic_id("cross-kv")?,
            },
            cache: CrossAttentionCachePolicy::CacheProjections,
            masking: CrossAttentionMaskSpec::Full,
        })),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::CrossAttentionCacheWithoutStateWrite,
        ),
    ))
});

case_fn!(reject_multimodal_placeholder_unknown_modality, {
    let fixture = Fixture::new()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Multimodal,
        "high-multimodal",
        HighSemanticSpec::MultimodalSequenceAssembly(Box::new(MultimodalSequenceAssemblySpec {
            modalities: vec![ModalityInputContract {
                modality: semantic_name("image")?,
                encoder: semantic_id("image-encoder")?,
            }],
            placeholders: vec![PlaceholderContract {
                modality: semantic_name("audio")?,
                token: 1,
            }],
            patch_layout: PatchLayoutSpec::new(vec![14, 14])?,
            spatial_merge: None,
            temporal_mapping: None,
            position_mapping: PositionAxisMapping::new(
                [(
                    AxisName::new("height").map_err(tensor_refusal)?,
                    semantic_name("spatial")?,
                )]
                .into_iter()
                .collect(),
            )?,
        })),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::MultimodalPlaceholderUnknownModality {
                modality: semantic_name("audio")?,
            },
        ),
    ))
});

case_fn!(reject_position_section_unmapped, {
    let fixture = Fixture::new()?;
    let rotary = RotaryPositionSpec::new(
        128,
        1_000_000.0,
        RotaryInterleave::Halved,
        32_768,
        PositionScaling::None,
    )?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::PositionEncoding(LayeredPositionEncoding {
            encoding: PositionEncodingSpec::MultiAxisRotary(
                tenta_ir::MultiAxisRotaryPositionSpec {
                    rotary,
                    sections: vec![
                        tenta_ir::PositionSection::new(semantic_name("temporal")?, 16)?,
                        tenta_ir::PositionSection::new(semantic_name("spatial")?, 48)?,
                    ],
                    axis_mapping: PositionAxisMapping::new(
                        [(
                            AxisName::new("time").map_err(tensor_refusal)?,
                            semantic_name("temporal")?,
                        )]
                        .into_iter()
                        .collect(),
                    )?,
                },
            ),
            layers: LayerAssignment::AllLayers,
        }),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::PositionSectionMismatch {
                defect: tenta_ir::PositionSectionDefect::UnmappedSection(semantic_name("spatial")?),
            },
        ),
    ))
});

case_fn!(reject_understated_communication, {
    let fixture = Fixture::new()?;
    let module = core_module(vec![
        core_op(
            1,
            fixture.operation("collective")?,
            CorePayload::Communication(tenta_ir::CommunicationKind::Send),
        )
        .with_result(fixture.value(1, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::EffectsAndAliasing,
            Location::Op(OpId::new(1)),
            RefusalKind::UnderstatedCommunication,
        ),
    ))
});

case_fn!(reject_illegal_recompute_of_a_state_write, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    let module = Module {
        body: Region::new(RegionId::new(0)).with_ops(vec![
            Op::new(
                OpId::new(1),
                fixture.operation("mid")?,
                OperationPayload::Mid(Box::new(MidDecisions {
                    fusion: FusionBoundary::Barrier,
                    materialization: Materialization::Recompute,
                    placement: None,
                    quantization: None,
                })),
            )
            .with_result(fixture.value(1, vec![4])?)
            .with_effects(EffectSet::pure().with_write(ResourceRef::State(slot))),
        ]),
        ..Module::empty(Dialect::Mid)
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::EffectsAndAliasing,
            Location::Op(OpId::new(1)),
            RefusalKind::IllegalRecompute {
                obstacle: RecomputeObstacle::WritesState,
            },
        ),
    ))
});

case_fn!(reject_lowering_witness_unknown_op, {
    let fixture = Fixture::new()?;
    let source = core_module(vec![
        core_op(1, fixture.operation("source")?, CorePayload::Tensor)
            .with_result(fixture.value(1, vec![4])?),
    ]);
    let verified = match verify(&source, &fixture.context()) {
        Ok(verified) => verified,
        Err(produced) => {
            return Ok(CaseOutcome::Refused {
                produced,
                expected: Box::new(Refusal::at(
                    CheckClass::SemanticPreservation,
                    Location::Op(OpId::new(99)),
                    RefusalKind::LoweringWitnessUnknownOp { op: OpId::new(99) },
                )),
            });
        }
    };
    let witness = LoweringWitness::new(vec![LoweringStep {
        source: OpId::new(1),
        results: [OpId::new(99)].into_iter().collect(),
        transform: PlanTransform::Decomposition,
    }])?;
    Ok(
        match verify_lowering(&verified, &source, &witness, &fixture.context()) {
            Ok(_) => CaseOutcome::Accepted,
            Err(produced) => CaseOutcome::Refused {
                produced,
                expected: Box::new(Refusal::at(
                    CheckClass::SemanticPreservation,
                    Location::Op(OpId::new(99)),
                    RefusalKind::LoweringWitnessUnknownOp { op: OpId::new(99) },
                )),
            },
        },
    )
});

case_fn!(reject_value_limit_exceeded, {
    let fixture = Fixture::new()?.with_limits(GraphLimits::new(64, 1, 8, 8)?);
    let source = fixture.operation("source")?;
    let module = core_module(vec![
        core_op(1, source.clone(), CorePayload::Tensor).with_result(fixture.value(1, vec![4])?),
        core_op(2, source, CorePayload::Tensor).with_result(fixture.value(2, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::GraphBounds,
            Location::Op(OpId::new(2)),
            RefusalKind::ValueLimitExceeded { limit: 1, found: 2 },
        ),
    ))
});

case_fn!(reject_operand_limit_exceeded, {
    let fixture = Fixture::new()?.with_limits(GraphLimits::new(64, 64, 1, 8)?);
    let module = Module {
        inputs: vec![fixture.value(1, vec![4])?, fixture.value(2, vec![4])?],
        ..core_module(vec![
            core_op(1, fixture.operation("binary-equal")?, CorePayload::Tensor)
                .with_operands(vec![ValueId::new(1), ValueId::new(2)])
                .with_result(fixture.value(3, vec![4])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::GraphBounds,
            Location::Op(OpId::new(1)),
            RefusalKind::OperandLimitExceeded { limit: 1, found: 2 },
        ),
    ))
});

// =================================================================================================
// The defects an external review found, each now a case
// =================================================================================================

case_fn!(reject_duplicate_operation_id, {
    let fixture = Fixture::new()?;
    let source = fixture.operation("source")?;
    let module = core_module(vec![
        core_op(1, source.clone(), CorePayload::Tensor).with_result(fixture.value(1, vec![4])?),
        core_op(1, source, CorePayload::Tensor).with_result(fixture.value(2, vec![4])?),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::ValueDominanceAndSsa,
            Location::Op(OpId::new(1)),
            RefusalKind::DuplicateOperationId { op: OpId::new(1) },
        ),
    ))
});

case_fn!(reject_duplicate_region_id, {
    let fixture = Fixture::new()?;
    let source = fixture.operation("source")?;
    let nested = |op_id: u32, value_id: u32| -> Result<Op, Refusal> {
        let inner = Region::new(RegionId::new(1)).with_ops(vec![
            core_op(
                op_id.saturating_add(10),
                source.clone(),
                CorePayload::Tensor,
            )
            .with_result(fixture.value(value_id.saturating_add(10), vec![4])?),
        ]);
        let mut op = core_op(op_id, source.clone(), CorePayload::Tensor)
            .with_result(fixture.value(value_id, vec![4])?);
        op.regions.push(inner);
        Ok(op)
    };
    let module = core_module(vec![nested(1, 1)?, nested(2, 2)?]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::ValueDominanceAndSsa,
            Location::Region(RegionId::new(1)),
            RefusalKind::DuplicateRegionId {
                region: RegionId::new(1),
            },
        ),
    ))
});

case_fn!(reject_custom_family_mismatch, {
    let fixture = Fixture::new()?;
    // `vendor-rope` is registered as a position encoding. Using it as an attention memory resolves
    // in the numeric registry and is still the wrong thing.
    let id = RegisteredSemanticId::new(
        namespace()?,
        semantic_name("vendor-rope")?,
        SemanticVersion::new(1),
        content_hash("custom-schema")?,
    );
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::AttentionMemory(AttentionMemorySpec::Custom(
            CustomAttentionMemoryId::new(id.clone()),
        )),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::RegisteredSemantics,
            Location::Op(OpId::new(1)),
            RefusalKind::CustomFamilyMismatch {
                id: Box::new(id),
                expected: CustomFamily::AttentionMemory,
                registered: CustomFamily::PositionEncoding,
            },
        ),
    ))
});

case_fn!(reject_unregistered_spec_reference, {
    let fixture = Fixture::new()?;
    let id = unregistered_id()?;
    let module = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::MoERouting(Box::new(MoERoutingSpec {
            score: RouterScoreFunction { score: id.clone() },
            ..routing(
                Some(DeterministicTieBreak::LowestIndex),
                Some(ExpertOverflowPolicy::Drop),
            )?
        })),
    )?;
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::RegisteredSemantics,
            Location::Op(OpId::new(1)),
            RefusalKind::UnregisteredSemanticReference { id: Box::new(id) },
        ),
    ))
});

case_fn!(reject_transcode_in_nested_region, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    let source = fixture.operation("source")?;
    let inner = Region::new(RegionId::new(1)).with_ops(vec![
        core_op(
            2,
            source.clone(),
            CorePayload::StateTranscode(tenta_ir::StateTranscode::new(
                slot,
                tenta_ir::StateRepresentationPoint {
                    phase: StateEncodingPhase::AtRest,
                    encoding: fixture.encoding_at_rest.clone(),
                },
                tenta_ir::StateRepresentationPoint {
                    phase: StateEncodingPhase::InUse,
                    encoding: fixture.encoding_in_use.clone(),
                },
            )),
        )
        .with_result(fixture.value(2, vec![4])?),
    ]);
    let mut outer = core_op(
        1,
        source,
        CorePayload::ControlFlow(ControlFlowKind::Conditional),
    )
    .with_result(fixture.value(1, vec![4])?);
    outer.regions.push(inner);
    let module = Module {
        state: vec![StateRepresentation::new(
            slot,
            StateEncodingPhase::AtRest,
            fixture.encoding_at_rest.clone(),
        )],
        ..core_module(vec![outer])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::StateRepresentation,
            Location::Op(OpId::new(2)),
            RefusalKind::TranscodeInNestedRegion { slot },
        ),
    ))
});

case_fn!(reject_aliasing_conflict_across_regions, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    let write = |id: u32, value: Value| -> Result<Op, Refusal> {
        Ok(core_op(
            id,
            fixture.operation("state-write")?,
            CorePayload::StateAccess(StateAccessContract::new(
                slot,
                StateAccessOperation::Overwrite,
                StateEncodingPhase::InUse,
                fixture.encoding_in_use.clone(),
            )),
        )
        .with_result(value)
        .with_effects(EffectSet::pure().with_write(ResourceRef::State(slot))))
    };
    let body = Region::new(RegionId::new(1)).with_ops(vec![write(3, fixture.value(3, vec![4])?)?]);
    let mut loop_op = core_op(
        1,
        fixture.operation("source")?,
        CorePayload::ControlFlow(ControlFlowKind::Loop),
    )
    .with_result(fixture.value(1, vec![4])?);
    loop_op.regions.push(body);
    let module = Module {
        state: vec![StateRepresentation::new(
            slot,
            StateEncodingPhase::InUse,
            fixture.encoding_in_use.clone(),
        )],
        ..core_module(vec![loop_op, write(2, fixture.value(2, vec![4])?)?])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::EffectsAndAliasing,
            Location::Op(OpId::new(3)),
            RefusalKind::AliasingConflict {
                resource: ResourceRef::State(slot),
                other: OpId::new(2),
            },
        ),
    ))
});

case_fn!(reject_indexed_sparse_numeric_contract_changed, {
    let fixture = Fixture::new()?;
    let source = indexed_sparse(&fixture)?;
    let verified = verify(&source, &fixture.context()).map_err(first_refusal)?;
    let lowered = high_spec_module(
        &fixture,
        DomainDialect::Language,
        "high",
        HighSemanticSpec::AttentionMemory(AttentionMemorySpec::DenseKv(DenseKvSpec {
            query_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            window: AttentionWindow::Full,
        })),
    )?;
    let witness = LoweringWitness::new(vec![LoweringStep {
        source: OpId::new(1),
        results: [OpId::new(1)].into_iter().collect(),
        // The index was materialized, and the answer is now graded against another contract.
        transform: PlanTransform::IndexMaterialization {
            numeric_contract: NumericContractRef::new(content_hash("another-contract")?),
        },
    }])?;
    Ok(
        match verify_lowering(&verified, &lowered, &witness, &fixture.context()) {
            Ok(_) => CaseOutcome::Accepted,
            Err(produced) => CaseOutcome::Refused {
                produced,
                expected: Box::new(Refusal::at(
                    CheckClass::DialectLegality,
                    Location::Op(OpId::new(1)),
                    RefusalKind::IndexedSparseLoweredToDense {
                        defect: IndexedSparseDefect::NumericContractChanged,
                    },
                )),
            },
        },
    )
});

case_fn!(reject_indexed_sparse_lowered_out_of_the_high_dialect, {
    let fixture = Fixture::new()?;
    let source = indexed_sparse(&fixture)?;
    let verified = verify(&source, &fixture.context()).map_err(first_refusal)?;
    // The lowering chapter 9.1 is actually about: the attention leaves the High dialect entirely
    // and no `AttentionMemorySpec` survives in the result to be recognized.
    let lowered = core_module(vec![
        core_op(2, fixture.operation("source")?, CorePayload::Tensor)
            .with_result(fixture.value(2, vec![4])?),
    ]);
    let witness = LoweringWitness::new(vec![LoweringStep {
        source: OpId::new(1),
        results: [OpId::new(2)].into_iter().collect(),
        transform: PlanTransform::Decomposition,
    }])?;
    Ok(
        match verify_lowering(&verified, &lowered, &witness, &fixture.context()) {
            Ok(_) => CaseOutcome::Accepted,
            Err(produced) => CaseOutcome::Refused {
                produced,
                expected: Box::new(Refusal::at(
                    CheckClass::DialectLegality,
                    Location::Op(OpId::new(1)),
                    RefusalKind::IndexedSparseLoweredToDense {
                        defect: IndexedSparseDefect::NoPlanTransform,
                    },
                )),
            },
        },
    )
});

case_fn!(reject_result_type_mismatch, {
    let fixture = Fixture::new()?;
    let integer = fixture.value_type(vec![4], &fixture.i32_element)?;
    let module = core_module(vec![
        core_op(1, fixture.operation("float-result")?, CorePayload::Tensor)
            .with_result(Value::new(ValueId::new(1), integer)),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::TypesShapesLayouts,
            Location::Op(OpId::new(1)),
            RefusalKind::ElementTypeMismatch {
                role: ValueRole::Result,
                index: 0,
                expected: Box::new(fixture.f32_element.clone()),
                found: Box::new(fixture.i32_element.clone()),
            },
        ),
    ))
});

case_fn!(reject_duplicate_lowering_step, {
    let step = |results: [OpId; 1]| LoweringStep {
        source: OpId::new(1),
        results: results.into_iter().collect(),
        transform: PlanTransform::Decomposition,
    };
    Ok(
        match LoweringWitness::new(vec![step([OpId::new(2)]), step([OpId::new(3)])]) {
            Ok(_) => CaseOutcome::Accepted,
            Err(refusal) => CaseOutcome::Refused {
                produced: RefusalSet::one(refusal),
                expected: Box::new(Refusal::at(
                    CheckClass::SemanticPreservation,
                    Location::Op(OpId::new(1)),
                    RefusalKind::DuplicateLoweringStep {
                        source: OpId::new(1),
                    },
                )),
            },
        },
    )
});

// =================================================================================================
// Round 2: the fields chapter 9.1 declares and nothing used to read, the second direction of
// semantic preservation, the exactness a transcode has to claim, and chapter 9.3's schedulable
// regions
// =================================================================================================

/// Verifies a source, lowers it and compares the refusal against the one the case was written for.
///
/// A source that does not verify fails the case, which is what it should do: a lowering case whose
/// input was already broken proves nothing about the lowering.
fn lowered(
    fixture: &Fixture,
    source: &Module,
    result: &Module,
    witness: &LoweringWitness,
    expected: Refusal,
) -> CaseOutcome {
    let verified = match verify(source, &fixture.context()) {
        Ok(verified) => verified,
        Err(produced) => {
            return CaseOutcome::Refused {
                produced,
                expected: Box::new(expected),
            };
        }
    };
    match verify_lowering(&verified, result, witness, &fixture.context()) {
        Ok(_) => CaseOutcome::Accepted,
        Err(produced) => CaseOutcome::Refused {
            produced,
            expected: Box::new(expected),
        },
    }
}

fn one_step_witness() -> Result<LoweringWitness, Refusal> {
    LoweringWitness::new(vec![LoweringStep {
        source: OpId::new(1),
        results: [OpId::new(1)].into_iter().collect(),
        transform: PlanTransform::Decomposition,
    }])
}

/// One operation, with the effects the case is about, in a Core module.
fn effectful_module(fixture: &Fixture, effects: EffectSet) -> Result<Module, Refusal> {
    Ok(core_module(vec![
        core_op(1, fixture.operation("source")?, CorePayload::Tensor)
            .with_result(fixture.value(1, vec![4])?)
            .with_effects(effects),
    ]))
}

fn dropped_effect_case(
    fixture: &Fixture,
    effects: EffectSet,
    missing: MissingEffect,
) -> Result<CaseOutcome, Refusal> {
    let source = effectful_module(fixture, effects)?;
    let result = effectful_module(fixture, EffectSet::pure())?;
    Ok(lowered(
        fixture,
        &source,
        &result,
        &one_step_witness()?,
        Refusal::at(
            CheckClass::SemanticPreservation,
            Location::Op(OpId::new(1)),
            RefusalKind::LoweringDroppedEffect {
                source: OpId::new(1),
                missing,
            },
        ),
    ))
}

case_fn!(reject_lowering_that_drops_rng, {
    let fixture = Fixture::new()?;
    dropped_effect_case(&fixture, EffectSet::pure().with_rng(), MissingEffect::Rng)
});

case_fn!(reject_lowering_that_drops_communication, {
    let fixture = Fixture::new()?;
    dropped_effect_case(
        &fixture,
        EffectSet::pure().with_communication(),
        MissingEffect::Communication,
    )
});

case_fn!(reject_lowering_that_drops_fallibility, {
    let fixture = Fixture::new()?;
    dropped_effect_case(
        &fixture,
        EffectSet::pure().with_may_fail(),
        MissingEffect::MayFail,
    )
});

case_fn!(reject_lowering_that_drops_an_allocation, {
    let fixture = Fixture::new()?;
    dropped_effect_case(
        &fixture,
        EffectSet::pure().with_allocation(tenta_ir::ResourceClass::Workspace),
        MissingEffect::Allocation(tenta_ir::ResourceClass::Workspace),
    )
});

case_fn!(reject_lowering_that_adds_a_state_write, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    let source = effectful_module(&fixture, EffectSet::pure())?;
    let result = effectful_module(
        &fixture,
        EffectSet::pure().with_write(ResourceRef::State(slot)),
    )?;
    Ok(lowered(
        &fixture,
        &source,
        &result,
        &one_step_witness()?,
        Refusal::at(
            CheckClass::SemanticPreservation,
            Location::Op(OpId::new(1)),
            RefusalKind::LoweringAddedEffect {
                source: OpId::new(1),
                added: MissingEffect::Write(ResourceRef::State(slot)),
            },
        ),
    ))
});

case_fn!(reject_lowering_that_adds_rng, {
    let fixture = Fixture::new()?;
    let source = effectful_module(&fixture, EffectSet::pure())?;
    let result = effectful_module(&fixture, EffectSet::pure().with_rng())?;
    Ok(lowered(
        &fixture,
        &source,
        &result,
        &one_step_witness()?,
        Refusal::at(
            CheckClass::SemanticPreservation,
            Location::Op(OpId::new(1)),
            RefusalKind::LoweringAddedEffect {
                source: OpId::new(1),
                added: MissingEffect::Rng,
            },
        ),
    ))
});

case_fn!(reject_lowering_whose_result_breaches_the_bounds, {
    // The lowered module is walked under the same limits as the source, and the walk's refusal is
    // the answer. Before the walk propagated, an oversized result was reported as an empty graph
    // that had dropped every effect the source declared — a fabricated reason in front of the real
    // one.
    let fixture = Fixture::new()?.with_limits(GraphLimits::new(1, 1024, 64, 8)?);
    let source = effectful_module(&fixture, EffectSet::pure())?;
    let operation = fixture.operation("source")?;
    let result = core_module(vec![
        core_op(1, operation.clone(), CorePayload::Tensor).with_result(fixture.value(1, vec![4])?),
        core_op(2, operation, CorePayload::Tensor).with_result(fixture.value(2, vec![4])?),
    ]);
    Ok(lowered(
        &fixture,
        &source,
        &result,
        &one_step_witness()?,
        Refusal::at(
            CheckClass::GraphBounds,
            Location::Module,
            RefusalKind::OperationLimitExceeded { limit: 1, found: 2 },
        ),
    ))
});

case_fn!(reject_transcode_declared_exact, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    // The transcode changes the encoding and leaves `exactness` at the constructor's `Exact`.
    let module = Module {
        state: vec![StateRepresentation::new(
            slot,
            StateEncodingPhase::AtRest,
            fixture.encoding_at_rest.clone(),
        )],
        ..core_module(vec![
            core_op(
                1,
                fixture.operation("source")?,
                CorePayload::StateTranscode(tenta_ir::StateTranscode::new(
                    slot,
                    tenta_ir::StateRepresentationPoint {
                        phase: StateEncodingPhase::AtRest,
                        encoding: fixture.encoding_at_rest.clone(),
                    },
                    tenta_ir::StateRepresentationPoint {
                        phase: StateEncodingPhase::AtRest,
                        encoding: fixture.encoding_in_use.clone(),
                    },
                )),
            )
            .with_result(fixture.value(1, vec![4])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::NumericContract,
            Location::Op(OpId::new(1)),
            RefusalKind::TranscodeDeclaredExact {
                slot,
                from: Box::new(fixture.encoding_at_rest.clone()),
                to: Box::new(fixture.encoding_in_use.clone()),
            },
        ),
    ))
});

case_fn!(reject_unregistered_state_encoding, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    // Named, never registered. Invariant 76 is about the identity, not about the spelling.
    let encoding = fixture.custom_encoding("ghost-kv")?;
    let module = Module {
        state: vec![StateRepresentation::new(
            slot,
            StateEncodingPhase::AtRest,
            encoding.clone(),
        )],
        ..core_module(vec![
            core_op(1, fixture.operation("source")?, CorePayload::Tensor)
                .with_result(fixture.value(1, vec![4])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::RegisteredSemantics,
            Location::Module,
            RefusalKind::UnregisteredCustom {
                family: CustomFamily::StateEncoding,
                id: Box::new(encoding),
            },
        ),
    ))
});

case_fn!(reject_state_encoding_family_mismatch, {
    let fixture = Fixture::new()?;
    let slot = StateSlot::new(1);
    // `vendor-rope` is registered — as a position encoding. A transcode target is where an
    // encoding enters the graph without ever being declared, so it is the site this case uses.
    let encoding = fixture.custom_encoding("vendor-rope")?;
    let module = Module {
        state: vec![StateRepresentation::new(
            slot,
            StateEncodingPhase::AtRest,
            fixture.encoding_at_rest.clone(),
        )],
        ..core_module(vec![
            transcode_op(
                1,
                fixture.operation("source")?,
                tenta_ir::StateTranscode::new(
                    slot,
                    tenta_ir::StateRepresentationPoint {
                        phase: StateEncodingPhase::AtRest,
                        encoding: fixture.encoding_at_rest.clone(),
                    },
                    tenta_ir::StateRepresentationPoint {
                        phase: StateEncodingPhase::AtRest,
                        encoding: encoding.clone(),
                    },
                ),
            )?
            .with_result(fixture.value(1, vec![4])?),
        ])
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::RegisteredSemantics,
            Location::Op(OpId::new(1)),
            RefusalKind::CustomFamilyMismatch {
                id: Box::new(encoding),
                expected: CustomFamily::StateEncoding,
                registered: CustomFamily::PositionEncoding,
            },
        ),
    ))
});

fn mid_decisions() -> MidDecisions {
    MidDecisions {
        fusion: FusionBoundary::Barrier,
        materialization: Materialization::Cache,
        placement: None,
        quantization: None,
    }
}

case_fn!(reject_schedulable_region_that_communicates, {
    let fixture = Fixture::new()?;
    let inner = Region::new(RegionId::new(1)).with_ops(vec![
        Op::new(
            OpId::new(2),
            fixture.operation("mid-collective")?,
            OperationPayload::Mid(Box::new(mid_decisions())),
        )
        .with_result(fixture.value(2, vec![4])?)
        .with_effects(EffectSet::pure().with_communication()),
    ]);
    let mut outer = Op::new(
        OpId::new(1),
        fixture.operation("mid")?,
        OperationPayload::Mid(Box::new(mid_decisions())),
    )
    .with_result(fixture.value(1, vec![4])?)
    .with_scheduling(tenta_ir::RegionScheduling::SchedulableRegion);
    outer.regions.push(inner);
    let module = Module {
        body: Region::new(RegionId::new(0)).with_ops(vec![outer]),
        ..Module::empty(Dialect::Mid)
    };
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::EffectsAndAliasing,
            Location::Op(OpId::new(1)),
            RefusalKind::IllegalSchedulableRegion {
                obstacle: tenta_ir::SchedulingObstacle::Communicates,
                op: OpId::new(2),
            },
        ),
    ))
});

case_fn!(reject_scheduling_decision_outside_mid, {
    let fixture = Fixture::new()?;
    let module = core_module(vec![
        core_op(1, fixture.operation("source")?, CorePayload::Tensor)
            .with_result(fixture.value(1, vec![4])?)
            .with_scheduling(tenta_ir::RegionScheduling::SchedulableRegion),
    ]);
    Ok(refused(
        &module,
        &fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::SchedulingDecisionOutsideMid {
                level: DialectLevel::Core,
            },
        ),
    ))
});

// ---- the numbers inside the chapter 9.1 specifications -----------------------------------------

/// One malformed-specification case: a High module carrying `spec`, refused for `defect`.
fn malformed_spec_case(
    fixture: &Fixture,
    operation: &str,
    domain: DomainDialect,
    spec: HighSemanticSpec,
    defect: SpecificationDefect,
) -> Result<CaseOutcome, Refusal> {
    let module = high_spec_module(fixture, domain, operation, spec)?;
    Ok(refused(
        &module,
        fixture,
        Refusal::at(
            CheckClass::DialectLegality,
            Location::Op(OpId::new(1)),
            RefusalKind::MalformedSpecification { defect },
        ),
    ))
}

fn dense_kv(
    query_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    window: AttentionWindow,
) -> HighSemanticSpec {
    HighSemanticSpec::AttentionMemory(AttentionMemorySpec::DenseKv(DenseKvSpec {
        query_heads,
        kv_heads,
        head_dim,
        window,
    }))
}

case_fn!(reject_dense_kv_without_heads, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        dense_kv(32, 0, 128, AttentionWindow::Full),
        SpecificationDefect::ZeroAttentionHeadCount,
    )
});

case_fn!(reject_dense_kv_heads_not_grouped, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        dense_kv(30, 8, 128, AttentionWindow::Full),
        SpecificationDefect::QueryHeadsNotGroupedOverKvHeads,
    )
});

case_fn!(reject_dense_kv_without_head_dimension, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        dense_kv(32, 8, 0, AttentionWindow::Full),
        SpecificationDefect::ZeroHeadDimension,
    )
});

case_fn!(reject_zero_attention_window, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        dense_kv(32, 8, 128, AttentionWindow::Sliding { width: 0 }),
        SpecificationDefect::ZeroAttentionWindow,
    )
});

case_fn!(reject_zero_latent_dimension, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        HighSemanticSpec::AttentionMemory(AttentionMemorySpec::LatentCompressed(
            tenta_ir::LatentCompressedAttentionSpec {
                latent_dim: 0,
                projection: semantic_id("latent-projection")?,
                state_schema: state_schema("latent-kv")?,
            },
        )),
        SpecificationDefect::ZeroLatentDimension,
    )
});

case_fn!(reject_indexed_sparse_without_top_k, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        HighSemanticSpec::AttentionMemory(AttentionMemorySpec::IndexedSparse(
            IndexedSparseAttentionSpec {
                index: AttentionIndexSpec {
                    builder: semantic_id("index-builder")?,
                    version: SemanticVersion::new(1),
                },
                top_k: 0,
                tie_break: DeterministicTieBreak::LowestIndex,
                state_schema: state_schema("indexed-kv")?,
                numeric_contract: NumericContractRef::new(content_hash("indexed-contract")?),
            },
        )),
        SpecificationDefect::ZeroTopK,
    )
});

case_fn!(reject_index_version_disagrees_with_its_identity, {
    let fixture = Fixture::new()?;
    // The builder identity is version 1 and the specification declares version 2 beside it. Two
    // places holding one number, and the case that makes them one.
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        HighSemanticSpec::AttentionMemory(AttentionMemorySpec::IndexedSparse(
            IndexedSparseAttentionSpec {
                index: AttentionIndexSpec {
                    builder: semantic_id("index-builder")?,
                    version: SemanticVersion::new(2),
                },
                top_k: 64,
                tie_break: DeterministicTieBreak::LowestIndex,
                state_schema: state_schema("indexed-kv")?,
                numeric_contract: NumericContractRef::new(content_hash("indexed-contract")?),
            },
        )),
        SpecificationDefect::ReferenceVersionDisagreesWithIdentity,
    )
});

fn recurrence_spec(
    state_dim: u32,
    rows: u32,
    columns: u32,
    convolution: Option<ConvolutionStateSpec>,
) -> Result<LinearRecurrentAttentionSpec, Refusal> {
    Ok(LinearRecurrentAttentionSpec {
        recurrence: RecurrenceSpec {
            state_dim,
            decay: semantic_id("decay")?,
        },
        convolution,
        gating: GatingSpec {
            gate: semantic_id("gate")?,
        },
        state_layout: RecurrentStateLayout {
            rows,
            columns,
            schema: state_schema("recurrent-state")?,
        },
        chunk_equivalence: Some(ChunkEquivalenceContract::BitExact),
    })
}

case_fn!(reject_zero_recurrent_state_dimension, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        HighSemanticSpec::LinearRecurrentAttention(Box::new(recurrence_spec(0, 128, 128, None)?)),
        SpecificationDefect::ZeroRecurrentStateDimension,
    )
});

case_fn!(reject_zero_recurrent_state_extent, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        HighSemanticSpec::LinearRecurrentAttention(Box::new(recurrence_spec(128, 128, 0, None)?)),
        SpecificationDefect::ZeroRecurrentStateExtent,
    )
});

case_fn!(reject_zero_convolution_kernel_width, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        HighSemanticSpec::LinearRecurrentAttention(Box::new(recurrence_spec(
            128,
            128,
            128,
            Some(ConvolutionStateSpec {
                kernel_width: 0,
                channels: 128,
                schema: state_schema("conv-state")?,
            }),
        )?)),
        SpecificationDefect::ZeroConvolutionKernelWidth,
    )
});

case_fn!(reject_zero_convolution_channels, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        HighSemanticSpec::LinearRecurrentAttention(Box::new(recurrence_spec(
            128,
            128,
            128,
            Some(ConvolutionStateSpec {
                kernel_width: 4,
                channels: 0,
                schema: state_schema("conv-state")?,
            }),
        )?)),
        SpecificationDefect::ZeroConvolutionChannels,
    )
});

fn relative(buckets: u32, max_distance: u32) -> HighSemanticSpec {
    HighSemanticSpec::PositionEncoding(LayeredPositionEncoding {
        encoding: PositionEncodingSpec::Relative(tenta_ir::RelativePositionSpec {
            buckets,
            max_distance,
        }),
        layers: LayerAssignment::AllLayers,
    })
}

case_fn!(reject_zero_relative_position_buckets, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        relative(0, 128),
        SpecificationDefect::ZeroRelativePositionBuckets,
    )
});

case_fn!(reject_zero_relative_position_max_distance, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        relative(32, 0),
        SpecificationDefect::ZeroRelativePositionMaxDistance,
    )
});

fn yarn(
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
    attention_factor: f64,
) -> Result<HighSemanticSpec, Refusal> {
    Ok(HighSemanticSpec::PositionEncoding(
        LayeredPositionEncoding {
            encoding: PositionEncodingSpec::Yarn(tenta_ir::YarnPositionSpec {
                rotary: RotaryPositionSpec::new(
                    128,
                    10_000.0,
                    RotaryInterleave::Interleaved,
                    8_192,
                    PositionScaling::None,
                )?,
                factor,
                beta_fast,
                beta_slow,
                attention_factor,
            }),
            layers: LayerAssignment::AllLayers,
        },
    ))
}

case_fn!(reject_non_positive_yarn_factor, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        yarn(0.0, 32.0, 1.0, 0.1)?,
        SpecificationDefect::NonPositiveYarnFactor,
    )
});

case_fn!(reject_malformed_yarn_ramp, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        yarn(8.0, 1.0, 32.0, 0.1)?,
        SpecificationDefect::MalformedYarnRamp,
    )
});

fn assembly(
    spatial_merge: Option<tenta_ir::SpatialMergeSpec>,
    temporal_mapping: Option<tenta_ir::TemporalAxisSpec>,
) -> Result<HighSemanticSpec, Refusal> {
    Ok(HighSemanticSpec::MultimodalSequenceAssembly(Box::new(
        MultimodalSequenceAssemblySpec {
            modalities: vec![ModalityInputContract {
                modality: semantic_name("image")?,
                encoder: semantic_id("image-encoder")?,
            }],
            placeholders: vec![PlaceholderContract {
                modality: semantic_name("image")?,
                token: 151_655,
            }],
            patch_layout: PatchLayoutSpec::new(vec![14, 14])?,
            spatial_merge,
            temporal_mapping,
            position_mapping: PositionAxisMapping::new(
                [(
                    AxisName::new("time").map_err(tensor_refusal)?,
                    semantic_name("temporal")?,
                )]
                .into_iter()
                .collect(),
            )?,
        },
    )))
}

case_fn!(reject_zero_spatial_merge_factor, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high-multimodal",
        DomainDialect::Multimodal,
        assembly(Some(tenta_ir::SpatialMergeSpec { factor: 0 }), None)?,
        SpecificationDefect::ZeroSpatialMergeFactor,
    )
});

case_fn!(reject_zero_temporal_stride, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high-multimodal",
        DomainDialect::Multimodal,
        assembly(
            None,
            Some(tenta_ir::TemporalAxisSpec {
                axis: AxisName::new("time").map_err(tensor_refusal)?,
                stride: 0,
            }),
        )?,
        SpecificationDefect::ZeroTemporalStride,
    )
});

case_fn!(reject_expert_capacity_factor_out_of_range, {
    let fixture = Fixture::new()?;
    malformed_spec_case(
        &fixture,
        "high",
        DomainDialect::Language,
        HighSemanticSpec::MoERouting(Box::new(MoERoutingSpec {
            capacity: ExpertCapacityPolicy::Factor {
                numerator: 0,
                denominator: 4,
            },
            ..routing(
                Some(DeterministicTieBreak::LowestIndex),
                Some(ExpertOverflowPolicy::Drop),
            )?
        })),
        SpecificationDefect::ExpertCapacityFactorOutOfRange,
    )
});

accepted_fn!(accepts_mid_schedulable_region, {
    let fixture = Fixture::new()?;
    let inner = Region::new(RegionId::new(1)).with_ops(vec![
        Op::new(
            OpId::new(2),
            fixture.operation("mid")?,
            OperationPayload::Mid(Box::new(mid_decisions())),
        )
        .with_result(fixture.value(2, vec![4])?),
    ]);
    let mut outer = Op::new(
        OpId::new(1),
        fixture.operation("mid")?,
        OperationPayload::Mid(Box::new(mid_decisions())),
    )
    .with_result(fixture.value(1, vec![4])?)
    .with_scheduling(tenta_ir::RegionScheduling::SchedulableRegion);
    outer.regions.push(inner);
    let module = Module {
        body: Region::new(RegionId::new(0)).with_ops(vec![outer]),
        ..Module::empty(Dialect::Mid)
    };
    Ok(accepted(&module, &fixture))
});
