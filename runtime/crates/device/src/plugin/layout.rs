// =============================================================================
// File: layout.rs
// Description: The pinned layout of every ABI type, as one list. The test that pins it and the
//              artifact that publishes it read this list, so they cannot describe different ABIs.
// Example: assert_eq!(measured_layout(), PINNED_LAYOUT.to_vec());
// =============================================================================

//! The criterion is `struct_layout_is_pinned`: "the size and alignment of every ABI
//! structure are checked by a test; a layout change does not pass without a version bump". An earlier version of
//! this crate spelled the sizes out by hand in the test — thirteen of the thirty-nine types, and
//! two of the alignments — while the published artifact printed `size_of`/`align_of` at generation
//! time. So a layout change to any of the other twenty-six moved the artifact silently and passed
//! the suite.
//!
//! Here the expectation and the surface are one list. Adding an ABI type without a row fails
//! [`measured_layout`] against [`PINNED_LAYOUT`] by length; changing any type's layout fails it by
//! value, and the fix is a deliberate edit here together with a bump of
//! [`crate::plugin::version::PLUGIN_ABI_VERSION`].

use crate::plugin::api::{
    AsyncStateResultRepr, AsyncStepApi, BackendApi, BackendAttemptRecoveryApi, BackendCreateInfo,
    BatchMutationApi, BatchedPrefillApi, BindInfoRepr, BlockRangeRepr, CacheSharingApi,
    CapabilityBlobRepr, ChainedGreedyApi, ComputePrecisionApi, DeviceEntryRepr, DeviceListRepr,
    DeviceSpanApi, DiskDirectoryApi, DistributedInteropApi, ExecutableApi, ExecuteInfoRepr,
    ExecuteResultRepr, GreedyRowsApi, HealthRepr, MaintenanceCommitInfoRepr, ManagedGraphApi,
    MemoryApi, ModelArtifactLoadApi, ModelEncodeApi, ModelExecutionStateApi, ModelStepRowsApi,
    OpenedDeviceIdentityApi, OpenedDeviceIdentityReport, OptionalApiTable, PersistentStateApi,
    PlacementCapabilitiesApi, PluginTables, PrefixTransferApi, PrefixTransferAsyncApi,
    PromptChunkRunApi, QueuesEventsApi, RecurrentSnapshotsApi, RefusalReasonApi, RegionLendingApi,
    SampledRowsApi, SeatImageApi, SeatLifecycleApi, ServingSupportApi, SharedGraphWeightsApi,
    SpeculativeVerifyApi, SpeechBatchApi, SpeechPatchesApi, SpeechSynthesisApi, SpeechWindowApi,
    StateApi, StateEncodingApi, StateTieringApi, StateTransitionRepr, StepSideRowsApi,
    TelemetryHealthApi, TensorCompositionApi, TensorExchangeApi, TensorGraphApi,
    TensorGraphAsyncApi, TensorSpanApi, TowerAttachmentApi, WeightStreamingApi,
    WrongAnswerDeclarationRepr,
};
use crate::plugin::negotiation::NegotiationOfferRepr;
use crate::plugin::repr::DiskDirectoryRepr;
use crate::plugin::repr::PrefillChunkRepr;
use crate::plugin::repr::StepSideRowsRepr;
use crate::plugin::repr::{
    ArtifactRepr, AttemptRecoveryOperationCapabilityRepr, BackendAttemptStatusRepr,
    BackendSubmitIdentity, BatchedStepRepr, CacheEncodingRowRepr, ContentHashRepr,
    DurabilityProofRepr, EncodeInputRepr, ExecutionBufferRepr, KvBlockBytesRepr,
    ModelArtifactLoadCapabilityRepr, ModelHandle, ModelLoadContextRepr, ModelLoadHandle,
    ModelLoadWorkspacePairRepr, ModelShapeRepr, ModelSnapshotRepr, MutSliceRepr, OpaqueHandle,
    OperationAttemptKeyRepr, PlacementCapabilitiesRepr, PlacementLedgerRepr, PlacementReportRepr,
    PrefixContextRepr, ProfileRefRepr, RecoveryDomainPositionRepr, SeatCapacityRepr,
    SeatContextRepr, SeatReservationRepr, SecurityEnvelope, SliceRepr,
    StateRepresentationRequirementRepr, StreamingWindowRepr, WeightTiersRepr, WeightsOnDiskRepr,
    WorkingSetRepr, WorkspaceCapacityRepr, WorkspaceHandle, WorkspacePolicyRepr,
};
use crate::plugin::repr::{
    ChainedStepRepr, PrecisionCapabilityRepr, PrecisionRoleRepr, PrefixHoldingRepr,
    PrefixShareRepr, PrefixTransferRepr, RefusalReasonRepr, SeatAcquireRepr, SeatSupplyRepr,
    SnapshotStoreRepr, SynthesisAnswerRepr,
};
use crate::plugin::repr::{CommitVerifiedRepr, DeviceStageRepr, VerifyRunRepr};
use crate::plugin::repr::{CrossRegionRepr, FeatureWindowRepr, GreedyPickRepr};
use crate::plugin::repr::{
    DraftProposalRepr, SampledPickRepr, SamplingParamsRepr, SpeculativePickRepr,
};
use crate::plugin::repr::{
    GraphLoadAnswerRepr, GraphLoadRepr, GraphOutputRepr, GraphPortRepr, GraphRequestRepr,
    GraphTensorRepr,
};
use crate::plugin::repr::{
    LentRegionRepr, TransferAnswerRepr, TransferAsyncLimitsRepr, TransferSegmentRepr,
    TransferStateRepr,
};
use crate::plugin::repr::{SeatImageAnswerRepr, SeatImageLimitsRepr, SeatImageRepr};
use crate::plugin::repr::{
    SourceOperationContext, SourceParentEndpoint, SourceParentReply, SourceParentRequest,
};
use crate::plugin::repr::{
    SpeechFlowStepRepr, SpeechPatchesInfoRepr, SpeechPositionRepr, SpeechPrefillAnswerRepr,
    SpeechPrefillRepr, SpeechPrefillRowRepr, SpeechStepAnswerRepr, SpeechStepRowRepr,
};
use crate::plugin::repr::{StepStateRepr, SynthesisRequestRepr, VoiceInfoRepr};
use crate::plugin::repr::{
    TensorCompositionRepr, TensorLinkRepr, TensorMemberRepr, TensorPlacementQueryRepr,
    TensorPlacementRepr, TensorRankRepr,
};
use crate::plugin::repr::{
    UnitClassRepr, UnitHomeCountsRepr, UnitHomesRepr, UnitTierBytesRepr, UnitTierLedgerRepr,
    UnitTierPlanRepr,
};
use crate::plugin::status::Status;

/// One ABI type's name, size and alignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbiTypeLayout {
    pub name: &'static str,
    pub size: usize,
    pub align: usize,
}

macro_rules! abi_types {
    ($($type:ty),+ $(,)?) => {
        /// The layout this build gives every ABI type, in the published order.
        #[must_use]
        pub fn measured_layout() -> Vec<AbiTypeLayout> {
            vec![$(AbiTypeLayout {
                name: stringify!($type),
                size: std::mem::size_of::<$type>(),
                align: std::mem::align_of::<$type>(),
            }),+]
        }
    };
}

abi_types!(
    Status,
    OpaqueHandle,
    SliceRepr<u64>,
    MutSliceRepr<u8>,
    ExecutionBufferRepr,
    ContentHashRepr,
    ArtifactRepr,
    SecurityEnvelope,
    ProfileRefRepr,
    OperationAttemptKeyRepr,
    RecoveryDomainPositionRepr,
    AttemptRecoveryOperationCapabilityRepr,
    BackendAttemptStatusRepr,
    StateRepresentationRequirementRepr,
    DurabilityProofRepr,
    BackendSubmitIdentity,
    BackendCreateInfo,
    DeviceEntryRepr,
    DeviceListRepr,
    CapabilityBlobRepr,
    BindInfoRepr,
    ExecuteInfoRepr,
    ExecuteResultRepr,
    StateTransitionRepr,
    MaintenanceCommitInfoRepr,
    AsyncStateResultRepr,
    BlockRangeRepr,
    HealthRepr,
    WrongAnswerDeclarationRepr,
    ModelLoadContextRepr,
    SourceOperationContext,
    SourceParentRequest,
    SourceParentReply,
    SourceParentEndpoint,
    ModelArtifactLoadCapabilityRepr,
    ModelLoadHandle,
    ModelHandle,
    WorkspaceHandle,
    ModelShapeRepr,
    ModelSnapshotRepr,
    WorkspacePolicyRepr,
    ModelLoadWorkspacePairRepr,
    WorkspaceCapacityRepr,
    OpenedDeviceIdentityReport,
    OptionalApiTable<MemoryApi>,
    OptionalApiTable<QueuesEventsApi>,
    OptionalApiTable<BackendAttemptRecoveryApi>,
    OptionalApiTable<ExecutableApi>,
    OptionalApiTable<StateApi>,
    OptionalApiTable<StateEncodingApi>,
    OptionalApiTable<StateTieringApi>,
    OptionalApiTable<PersistentStateApi>,
    OptionalApiTable<BatchMutationApi>,
    OptionalApiTable<ManagedGraphApi>,
    OptionalApiTable<DistributedInteropApi>,
    OptionalApiTable<ModelArtifactLoadApi>,
    OptionalApiTable<OpenedDeviceIdentityApi>,
    NegotiationOfferRepr,
    PluginTables,
    BackendApi,
    MemoryApi,
    QueuesEventsApi,
    BackendAttemptRecoveryApi,
    ExecutableApi,
    StateApi,
    StateEncodingApi,
    StateTieringApi,
    PersistentStateApi,
    BatchMutationApi,
    ManagedGraphApi,
    DistributedInteropApi,
    TelemetryHealthApi,
    ModelArtifactLoadApi,
    OpenedDeviceIdentityApi,
    SeatContextRepr,
    SeatReservationRepr,
    SeatCapacityRepr,
    PlacementReportRepr,
    PrefixContextRepr,
    BatchedStepRepr,
    OptionalApiTable<ModelExecutionStateApi>,
    ModelExecutionStateApi,
    PlacementLedgerRepr,
    OptionalApiTable<ServingSupportApi>,
    ServingSupportApi,
    OptionalApiTable<ModelStepRowsApi>,
    ModelStepRowsApi,
    PlacementCapabilitiesRepr,
    CacheEncodingRowRepr,
    KvBlockBytesRepr,
    WorkingSetRepr,
    OptionalApiTable<PlacementCapabilitiesApi>,
    PlacementCapabilitiesApi,
    StreamingWindowRepr,
    WeightTiersRepr,
    OptionalApiTable<WeightStreamingApi>,
    WeightStreamingApi,
    WeightsOnDiskRepr,
    EncodeInputRepr,
    OptionalApiTable<ModelEncodeApi>,
    ModelEncodeApi,
    GraphLoadRepr,
    GraphLoadAnswerRepr,
    GraphPortRepr,
    GraphRequestRepr,
    GraphTensorRepr,
    GraphOutputRepr,
    OptionalApiTable<TensorGraphApi>,
    TensorGraphApi,
    VerifyRunRepr,
    CommitVerifiedRepr,
    OptionalApiTable<SpeculativeVerifyApi>,
    SpeculativeVerifyApi,
    DeviceStageRepr,
    OptionalApiTable<DeviceSpanApi>,
    DeviceSpanApi,
    PrecisionRoleRepr,
    PrecisionCapabilityRepr,
    OptionalApiTable<ComputePrecisionApi>,
    ComputePrecisionApi,
    TensorRankRepr,
    TensorPlacementQueryRepr,
    TensorPlacementRepr,
    TensorLinkRepr,
    OptionalApiTable<TensorSpanApi>,
    TensorSpanApi,
    TensorCompositionRepr,
    OptionalApiTable<TensorCompositionApi>,
    TensorCompositionApi,
    TensorMemberRepr,
    OptionalApiTable<TensorExchangeApi>,
    TensorExchangeApi,
    PrefixShareRepr,
    PrefixHoldingRepr,
    OptionalApiTable<CacheSharingApi>,
    CacheSharingApi,
    SnapshotStoreRepr,
    OptionalApiTable<RecurrentSnapshotsApi>,
    RecurrentSnapshotsApi,
    PrefixTransferRepr,
    OptionalApiTable<PrefixTransferApi>,
    PrefixTransferApi,
    PrefillChunkRepr,
    OptionalApiTable<BatchedPrefillApi>,
    BatchedPrefillApi,
    FeatureWindowRepr,
    CrossRegionRepr,
    OptionalApiTable<SpeechWindowApi>,
    SpeechWindowApi,
    GreedyPickRepr,
    OptionalApiTable<GreedyRowsApi>,
    GreedyRowsApi,
    VoiceInfoRepr,
    SynthesisRequestRepr,
    OptionalApiTable<SpeechSynthesisApi>,
    SpeechSynthesisApi,
    StepStateRepr,
    OptionalApiTable<AsyncStepApi>,
    AsyncStepApi,
    OptionalApiTable<TowerAttachmentApi>,
    TowerAttachmentApi,
    OptionalApiTable<SharedGraphWeightsApi>,
    SharedGraphWeightsApi,
    SeatAcquireRepr,
    SeatSupplyRepr,
    OptionalApiTable<SeatLifecycleApi>,
    SeatLifecycleApi,
    RefusalReasonRepr,
    OptionalApiTable<RefusalReasonApi>,
    RefusalReasonApi,
    SynthesisAnswerRepr,
    OptionalApiTable<SpeechBatchApi>,
    SpeechBatchApi,
    ChainedStepRepr,
    OptionalApiTable<ChainedGreedyApi>,
    ChainedGreedyApi,
    SamplingParamsRepr,
    SampledPickRepr,
    OptionalApiTable<SampledRowsApi>,
    SampledRowsApi,
    DraftProposalRepr,
    SpeculativePickRepr,
    UnitClassRepr,
    UnitTierPlanRepr,
    UnitHomeCountsRepr,
    UnitHomesRepr,
    UnitTierBytesRepr,
    UnitTierLedgerRepr,
    SeatImageRepr,
    SeatImageAnswerRepr,
    SeatImageLimitsRepr,
    OptionalApiTable<SeatImageApi>,
    SeatImageApi,
    TransferSegmentRepr,
    TransferStateRepr,
    TransferAnswerRepr,
    TransferAsyncLimitsRepr,
    OptionalApiTable<PrefixTransferAsyncApi>,
    PrefixTransferAsyncApi,
    DiskDirectoryRepr,
    OptionalApiTable<DiskDirectoryApi>,
    DiskDirectoryApi,
    OptionalApiTable<TensorGraphAsyncApi>,
    TensorGraphAsyncApi,
    OptionalApiTable<PromptChunkRunApi>,
    PromptChunkRunApi,
    OptionalApiTable<RegionLendingApi>,
    RegionLendingApi,
    LentRegionRepr,
    OptionalApiTable<StepSideRowsApi>,
    StepSideRowsApi,
    StepSideRowsRepr,
    OptionalApiTable<SpeechPatchesApi>,
    SpeechPatchesApi,
    SpeechPatchesInfoRepr,
    SpeechPositionRepr,
    SpeechFlowStepRepr,
    SpeechPrefillRepr,
    SpeechPrefillRowRepr,
    SpeechPrefillAnswerRepr,
    SpeechStepRowRepr,
    SpeechStepAnswerRepr,
);

const fn pinned(name: &'static str, size: usize, align: usize) -> AbiTypeLayout {
    AbiTypeLayout { name, size, align }
}

/// What the ABI's layout is, on a 64-bit platform.
///
/// A row here is the contract. Changing one is changing the ABI, which is why it takes an edit in
/// this file and a version bump, and why the artifact reads this list rather than measuring
/// independently.
pub const PINNED_LAYOUT: [AbiTypeLayout; 222] = [
    pinned("Status", 4, 4),
    pinned("OpaqueHandle", 16, 8),
    pinned("SliceRepr<u64>", 16, 8),
    pinned("MutSliceRepr<u8>", 16, 8),
    pinned("ExecutionBufferRepr", 32, 8),
    pinned("ContentHashRepr", 72, 4),
    pinned("ArtifactRepr", 88, 8),
    pinned("SecurityEnvelope", 16, 8),
    pinned("ProfileRefRepr", 184, 4),
    pinned("OperationAttemptKeyRepr", 96, 8),
    pinned("RecoveryDomainPositionRepr", 104, 8),
    pinned("AttemptRecoveryOperationCapabilityRepr", 32, 8),
    pinned("BackendAttemptStatusRepr", 160, 8),
    pinned("StateRepresentationRequirementRepr", 224, 8),
    pinned("DurabilityProofRepr", 152, 4),
    pinned("BackendSubmitIdentity", 216, 8),
    pinned("BackendCreateInfo", 32, 8),
    pinned("DeviceEntryRepr", 56, 8),
    pinned("DeviceListRepr", 16, 8),
    pinned("CapabilityBlobRepr", 32, 8),
    pinned("BindInfoRepr", 232, 8),
    pinned("ExecuteInfoRepr", 288, 8),
    pinned("ExecuteResultRepr", 128, 8),
    pinned("StateTransitionRepr", 520, 4),
    pinned("MaintenanceCommitInfoRepr", 112, 8),
    pinned("AsyncStateResultRepr", 48, 8),
    pinned("BlockRangeRepr", 24, 8),
    pinned("HealthRepr", 32, 8),
    pinned("WrongAnswerDeclarationRepr", 32, 8),
    pinned("ModelLoadContextRepr", 96, 8),
    pinned("SourceOperationContext", 64, 8),
    pinned("SourceParentRequest", 128, 8),
    pinned("SourceParentReply", 112, 8),
    pinned("SourceParentEndpoint", 32, 8),
    pinned("ModelArtifactLoadCapabilityRepr", 296, 8),
    pinned("ModelLoadHandle", 16, 8),
    pinned("ModelHandle", 16, 8),
    pinned("WorkspaceHandle", 16, 8),
    pinned("ModelShapeRepr", 552, 8),
    pinned("ModelSnapshotRepr", 1184, 8),
    pinned("WorkspacePolicyRepr", 72, 8),
    pinned("ModelLoadWorkspacePairRepr", 40, 8),
    pinned("WorkspaceCapacityRepr", 40, 8),
    pinned("OpenedDeviceIdentityReport", 32, 8),
    pinned("OptionalApiTable<MemoryApi>", 72, 8),
    pinned("OptionalApiTable<QueuesEventsApi>", 80, 8),
    pinned("OptionalApiTable<BackendAttemptRecoveryApi>", 88, 8),
    pinned("OptionalApiTable<ExecutableApi>", 96, 8),
    pinned("OptionalApiTable<StateApi>", 88, 8),
    pinned("OptionalApiTable<StateEncodingApi>", 64, 8),
    pinned("OptionalApiTable<StateTieringApi>", 72, 8),
    pinned("OptionalApiTable<PersistentStateApi>", 72, 8),
    pinned("OptionalApiTable<BatchMutationApi>", 40, 8),
    pinned("OptionalApiTable<ManagedGraphApi>", 48, 8),
    pinned("OptionalApiTable<DistributedInteropApi>", 56, 8),
    pinned("OptionalApiTable<ModelArtifactLoadApi>", 96, 8),
    pinned("OptionalApiTable<OpenedDeviceIdentityApi>", 24, 8),
    pinned("NegotiationOfferRepr", 272, 8),
    pinned("PluginTables", 2520, 8),
    pinned("BackendApi", 80, 8),
    pinned("MemoryApi", 64, 8),
    pinned("QueuesEventsApi", 72, 8),
    pinned("BackendAttemptRecoveryApi", 80, 8),
    pinned("ExecutableApi", 88, 8),
    pinned("StateApi", 80, 8),
    pinned("StateEncodingApi", 56, 8),
    pinned("StateTieringApi", 64, 8),
    pinned("PersistentStateApi", 64, 8),
    pinned("BatchMutationApi", 32, 8),
    pinned("ManagedGraphApi", 40, 8),
    pinned("DistributedInteropApi", 48, 8),
    pinned("TelemetryHealthApi", 48, 8),
    pinned("ModelArtifactLoadApi", 88, 8),
    pinned("OpenedDeviceIdentityApi", 16, 8),
    pinned("SeatContextRepr", 72, 8),
    pinned("SeatReservationRepr", 32, 8),
    pinned("SeatCapacityRepr", 64, 8),
    pinned("PlacementReportRepr", 112, 8),
    pinned("PrefixContextRepr", 104, 8),
    pinned("BatchedStepRepr", 24, 8),
    pinned("OptionalApiTable<ModelExecutionStateApi>", 120, 8),
    pinned("ModelExecutionStateApi", 112, 8),
    pinned("PlacementLedgerRepr", 264, 8),
    pinned("OptionalApiTable<ServingSupportApi>", 40, 8),
    pinned("ServingSupportApi", 32, 8),
    pinned("OptionalApiTable<ModelStepRowsApi>", 24, 8),
    pinned("ModelStepRowsApi", 16, 8),
    pinned("PlacementCapabilitiesRepr", 88, 8),
    pinned("CacheEncodingRowRepr", 24, 8),
    pinned("KvBlockBytesRepr", 72, 8),
    pinned("WorkingSetRepr", 96, 8),
    pinned("OptionalApiTable<PlacementCapabilitiesApi>", 48, 8),
    pinned("PlacementCapabilitiesApi", 40, 8),
    pinned("StreamingWindowRepr", 48, 8),
    pinned("WeightTiersRepr", 1056, 8),
    pinned("OptionalApiTable<WeightStreamingApi>", 64, 8),
    pinned("WeightStreamingApi", 56, 8),
    pinned("WeightsOnDiskRepr", 16, 8),
    pinned("EncodeInputRepr", 48, 8),
    pinned("OptionalApiTable<ModelEncodeApi>", 24, 8),
    pinned("ModelEncodeApi", 16, 8),
    pinned("GraphLoadRepr", 472, 8),
    pinned("GraphLoadAnswerRepr", 56, 8),
    pinned("GraphPortRepr", 192, 8),
    pinned("GraphRequestRepr", 40, 8),
    pinned("GraphTensorRepr", 104, 8),
    pinned("GraphOutputRepr", 112, 8),
    pinned("OptionalApiTable<TensorGraphApi>", 32, 8),
    pinned("TensorGraphApi", 24, 8),
    pinned("VerifyRunRepr", 40, 8),
    pinned("CommitVerifiedRepr", 24, 8),
    pinned("OptionalApiTable<SpeculativeVerifyApi>", 72, 8),
    pinned("SpeculativeVerifyApi", 64, 8),
    pinned("DeviceStageRepr", 32, 8),
    pinned("OptionalApiTable<DeviceSpanApi>", 40, 8),
    pinned("DeviceSpanApi", 32, 8),
    pinned("PrecisionRoleRepr", 56, 8),
    pinned("PrecisionCapabilityRepr", 104, 8),
    pinned("OptionalApiTable<ComputePrecisionApi>", 48, 8),
    pinned("ComputePrecisionApi", 40, 8),
    pinned("TensorRankRepr", 32, 8),
    pinned("TensorPlacementQueryRepr", 48, 8),
    pinned("TensorPlacementRepr", 80, 8),
    pinned("TensorLinkRepr", 40, 8),
    pinned("OptionalApiTable<TensorSpanApi>", 40, 8),
    pinned("TensorSpanApi", 32, 8),
    pinned("TensorCompositionRepr", 56, 8),
    pinned("OptionalApiTable<TensorCompositionApi>", 24, 8),
    pinned("TensorCompositionApi", 16, 8),
    pinned("TensorMemberRepr", 176, 8),
    pinned("OptionalApiTable<TensorExchangeApi>", 24, 8),
    pinned("TensorExchangeApi", 16, 8),
    pinned("PrefixShareRepr", 104, 8),
    pinned("PrefixHoldingRepr", 24, 8),
    pinned("OptionalApiTable<CacheSharingApi>", 56, 8),
    pinned("CacheSharingApi", 48, 8),
    pinned("SnapshotStoreRepr", 48, 8),
    pinned("OptionalApiTable<RecurrentSnapshotsApi>", 32, 8),
    pinned("RecurrentSnapshotsApi", 24, 8),
    pinned("PrefixTransferRepr", 128, 8),
    pinned("OptionalApiTable<PrefixTransferApi>", 32, 8),
    pinned("PrefixTransferApi", 24, 8),
    pinned("PrefillChunkRepr", 48, 8),
    pinned("OptionalApiTable<BatchedPrefillApi>", 24, 8),
    pinned("BatchedPrefillApi", 16, 8),
    pinned("FeatureWindowRepr", 40, 8),
    pinned("CrossRegionRepr", 40, 8),
    pinned("OptionalApiTable<SpeechWindowApi>", 40, 8),
    pinned("SpeechWindowApi", 32, 8),
    pinned("GreedyPickRepr", 16, 4),
    pinned("OptionalApiTable<GreedyRowsApi>", 40, 8),
    pinned("GreedyRowsApi", 32, 8),
    pinned("VoiceInfoRepr", 64, 8),
    pinned("SynthesisRequestRepr", 48, 8),
    pinned("OptionalApiTable<SpeechSynthesisApi>", 32, 8),
    pinned("SpeechSynthesisApi", 24, 8),
    pinned("StepStateRepr", 16, 8),
    pinned("OptionalApiTable<AsyncStepApi>", 48, 8),
    pinned("AsyncStepApi", 40, 8),
    pinned("OptionalApiTable<TowerAttachmentApi>", 24, 8),
    pinned("TowerAttachmentApi", 16, 8),
    pinned("OptionalApiTable<SharedGraphWeightsApi>", 24, 8),
    pinned("SharedGraphWeightsApi", 16, 8),
    pinned("SeatAcquireRepr", 16, 8),
    pinned("SeatSupplyRepr", 40, 8),
    pinned("OptionalApiTable<SeatLifecycleApi>", 56, 8),
    pinned("SeatLifecycleApi", 48, 8),
    pinned("RefusalReasonRepr", 272, 8),
    pinned("OptionalApiTable<RefusalReasonApi>", 24, 8),
    pinned("RefusalReasonApi", 16, 8),
    pinned("SynthesisAnswerRepr", 16, 8),
    pinned("OptionalApiTable<SpeechBatchApi>", 24, 8),
    pinned("SpeechBatchApi", 16, 8),
    pinned("ChainedStepRepr", 32, 8),
    pinned("OptionalApiTable<ChainedGreedyApi>", 48, 8),
    pinned("ChainedGreedyApi", 40, 8),
    pinned("SamplingParamsRepr", 32, 8),
    pinned("SampledPickRepr", 16, 4),
    pinned("OptionalApiTable<SampledRowsApi>", 48, 8),
    pinned("SampledRowsApi", 40, 8),
    pinned("DraftProposalRepr", 136, 4),
    pinned("SpeculativePickRepr", 16, 4),
    pinned("UnitClassRepr", 16, 8),
    pinned("UnitTierPlanRepr", 72, 8),
    pinned("UnitHomeCountsRepr", 24, 8),
    pinned("UnitHomesRepr", 176, 8),
    pinned("UnitTierBytesRepr", 24, 8),
    pinned("UnitTierLedgerRepr", 136, 8),
    pinned("SeatImageRepr", 120, 8),
    pinned("SeatImageAnswerRepr", 24, 8),
    pinned("SeatImageLimitsRepr", 48, 8),
    pinned("OptionalApiTable<SeatImageApi>", 40, 8),
    pinned("SeatImageApi", 32, 8),
    pinned("TransferSegmentRepr", 24, 8),
    pinned("TransferStateRepr", 32, 8),
    pinned("TransferAnswerRepr", 56, 8),
    pinned("TransferAsyncLimitsRepr", 64, 8),
    pinned("OptionalApiTable<PrefixTransferAsyncApi>", 96, 8),
    pinned("PrefixTransferAsyncApi", 88, 8),
    pinned("DiskDirectoryRepr", 1040, 8),
    pinned("OptionalApiTable<DiskDirectoryApi>", 24, 8),
    pinned("DiskDirectoryApi", 16, 8),
    pinned("OptionalApiTable<TensorGraphAsyncApi>", 40, 8),
    pinned("TensorGraphAsyncApi", 32, 8),
    pinned("OptionalApiTable<PromptChunkRunApi>", 24, 8),
    pinned("PromptChunkRunApi", 16, 8),
    pinned("OptionalApiTable<RegionLendingApi>", 24, 8),
    pinned("RegionLendingApi", 16, 8),
    pinned("LentRegionRepr", 32, 8),
    pinned("OptionalApiTable<StepSideRowsApi>", 32, 8),
    pinned("StepSideRowsApi", 24, 8),
    pinned("StepSideRowsRepr", 48, 8),
    pinned("OptionalApiTable<SpeechPatchesApi>", 48, 8),
    pinned("SpeechPatchesApi", 40, 8),
    pinned("SpeechPatchesInfoRepr", 88, 8),
    pinned("SpeechPositionRepr", 8, 4),
    pinned("SpeechFlowStepRepr", 16, 4),
    pinned("SpeechPrefillRepr", 72, 8),
    pinned("SpeechPrefillRowRepr", 80, 8),
    pinned("SpeechPrefillAnswerRepr", 8, 4),
    pinned("SpeechStepRowRepr", 24, 8),
    pinned("SpeechStepAnswerRepr", 16, 8),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::error::PluginRefusal;
    use crate::plugin::groups::GroupFunction;

    #[test]
    fn nano_shape_has_one_encoding_and_never_enters_periodic_placement() {
        let canonical = ModelShapeRepr::nemochonk_nano();
        let check = |s: &ModelShapeRepr| s.admit_nemochonk(GroupFunction::BeginModelLoad);
        assert!(check(&canonical).is_ok());
        assert_eq!(canonical.gdp[0].count_ones(), 8);
        assert_eq!(&canonical.gdp[1..], &[64, 3, 3]);
        assert!(canonical.admit().is_err());
        assert!(check(&recurrent_shape()).is_err());
        for i in 0..4 {
            let mut changed = canonical;
            changed.gdp[i] ^= 1;
            assert!(check(&changed).is_err());
            let mut periodic = recurrent_shape();
            periodic.gdp[i] = 1;
            assert!(periodic.admit().is_err());
        }
        let mut old = canonical;
        old.struct_size -= 32;
        assert!(check(&old).is_err());
        let mut changed = canonical;
        changed.rope_base_bits = (-0.0f32).to_bits();
        assert!(check(&changed).is_err());
        let mut interval = canonical;
        interval.recurrence_full_attention_interval = 5;
        assert!(check(&interval).is_err());
        assert!(interval.admit().is_err());
    }

    fn dense_shape() -> ModelShapeRepr {
        ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: 4,
            hidden: 64,
            feed_forward: 128,
            query_heads: 8,
            kv_heads: 4,
            head_dim: 8,
            kv_elements: 32,
            rotary_dim: 8,
            rope_base_bits: 10_000.0_f32.to_bits(),
            epsilon_bits: f32::EPSILON.to_bits(),
            context: 256,
            vocabulary: 4096,
            recurrence_present: 0,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: crate::plugin::repr::MoeShapeRepr::NONE,
            stream: crate::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: crate::plugin::repr::KvLayoutRepr::NONE,
            suppressed: crate::plugin::repr::SuppressedTokensRepr::NONE,
        }
    }

    fn recurrent_shape() -> ModelShapeRepr {
        ModelShapeRepr {
            recurrence_present: 1,
            recurrence_state: 16,
            recurrence_key_heads: 2,
            recurrence_value_heads: 2,
            recurrence_conv_kernel: 3,
            recurrence_full_attention_interval: 2,
            moe: crate::plugin::repr::MoeShapeRepr::NONE,
            stream: crate::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: crate::plugin::repr::KvLayoutRepr::NONE,
            ..dense_shape()
        }
    }

    fn canonical_hash(name: &str, version: u32, value: u8) -> ContentHashRepr {
        let schema = tenta_core_types::SchemaId::new(name, version).expect("valid schema");
        let hash = tenta_core_types::ContentHash::new(schema, [value; 32]);
        ContentHashRepr::of(&hash).expect("hash fits the ABI representation")
    }

    fn admitted_snapshot() -> ModelSnapshotRepr {
        let body_hash = canonical_hash("fixture-body", 1, 1);
        let schema_hash = canonical_hash("fixture-schema", 1, 2);
        ModelSnapshotRepr {
            struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
            source_artifact_hash: canonical_hash("fixture-artifact", 1, 3),
            source_artifact_length: 1,
            profile: ProfileRefRepr::new("fixture", 1, body_hash, schema_hash).unwrap(),
            shape_hash: canonical_hash("fixture-shape", 1, 4),
            shape: dense_shape(),
            pinned_model_hash: canonical_hash("fixture-model", 1, 5),
            pinned_processors_hash: canonical_hash("fixture-processors", 1, 6),
            pinned_configuration_hash: canonical_hash("fixture-config", 1, 7),
            snapshot_hash: canonical_hash("fixture-snapshot", 1, 8),
        }
    }

    #[test]
    fn abi9_representations_have_independent_c_layouts() {
        // ABI 75 appends the key/value layout block: 336 -> 448 bytes; ABI 85 the suppressed tokens: 448 -> 520.
        assert_eq!(std::mem::size_of::<ModelShapeRepr>(), 552);
        assert_eq!(std::mem::align_of::<ModelShapeRepr>(), 8);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, struct_size), 0);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, layers), 8);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, hidden), 16);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, feed_forward), 24);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, query_heads), 32);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, kv_heads), 40);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, head_dim), 48);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, kv_elements), 56);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, rotary_dim), 64);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, rope_base_bits), 72);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, epsilon_bits), 76);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, context), 80);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, vocabulary), 88);
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, recurrence_present), 96);
        assert_eq!(
            std::mem::offset_of!(ModelShapeRepr, recurrence_reserved),
            100
        );
        assert_eq!(std::mem::offset_of!(ModelShapeRepr, recurrence_state), 104);
        assert_eq!(
            std::mem::offset_of!(ModelShapeRepr, recurrence_key_heads),
            112
        );
        assert_eq!(
            std::mem::offset_of!(ModelShapeRepr, recurrence_value_heads),
            120
        );
        assert_eq!(
            std::mem::offset_of!(ModelShapeRepr, recurrence_conv_kernel),
            128
        );
        assert_eq!(
            std::mem::offset_of!(ModelShapeRepr, recurrence_full_attention_interval),
            136
        );

        assert_eq!(std::mem::size_of::<ModelSnapshotRepr>(), 1184);
        assert_eq!(std::mem::align_of::<ModelSnapshotRepr>(), 8);
        assert_eq!(std::mem::offset_of!(ModelSnapshotRepr, struct_size), 0);
        assert_eq!(
            std::mem::offset_of!(ModelSnapshotRepr, source_artifact_hash),
            8
        );
        assert_eq!(
            std::mem::offset_of!(ModelSnapshotRepr, source_artifact_length),
            80
        );
        assert_eq!(std::mem::offset_of!(ModelSnapshotRepr, profile), 88);
        assert_eq!(std::mem::offset_of!(ModelSnapshotRepr, shape_hash), 272);
        assert_eq!(std::mem::offset_of!(ModelSnapshotRepr, shape), 344);
        assert_eq!(
            std::mem::offset_of!(ModelSnapshotRepr, pinned_model_hash),
            896
        );
        assert_eq!(
            std::mem::offset_of!(ModelSnapshotRepr, pinned_processors_hash),
            968
        );
        assert_eq!(
            std::mem::offset_of!(ModelSnapshotRepr, pinned_configuration_hash),
            1040
        );
        assert_eq!(std::mem::offset_of!(ModelSnapshotRepr, snapshot_hash), 1112);

        assert_eq!(std::mem::size_of::<WorkspacePolicyRepr>(), 72);
        assert_eq!(std::mem::align_of::<WorkspacePolicyRepr>(), 8);
        assert_eq!(std::mem::offset_of!(WorkspacePolicyRepr, struct_size), 0);
        assert_eq!(std::mem::offset_of!(WorkspacePolicyRepr, pool_kind), 8);
        assert_eq!(std::mem::offset_of!(WorkspacePolicyRepr, pool_reserved), 12);
        assert_eq!(std::mem::offset_of!(WorkspacePolicyRepr, pool_value), 16);
        assert_eq!(
            std::mem::offset_of!(WorkspacePolicyRepr, weights_on_card_kind),
            24
        );
        assert_eq!(
            std::mem::offset_of!(WorkspacePolicyRepr, weights_on_card_value),
            32
        );
        assert_eq!(std::mem::offset_of!(WorkspacePolicyRepr, kv_in_host), 40);
        assert_eq!(std::mem::offset_of!(WorkspacePolicyRepr, seats), 48);
        assert_eq!(
            std::mem::offset_of!(WorkspacePolicyRepr, seats_reserved),
            52
        );
        assert_eq!(
            std::mem::offset_of!(WorkspacePolicyRepr, selected_context),
            56
        );
        assert_eq!(
            std::mem::offset_of!(WorkspacePolicyRepr, prefill_chunk_tokens),
            64
        );

        assert_eq!(std::mem::size_of::<ModelLoadWorkspacePairRepr>(), 40);
        assert_eq!(std::mem::align_of::<ModelLoadWorkspacePairRepr>(), 8);
        assert_eq!(
            std::mem::offset_of!(ModelLoadWorkspacePairRepr, struct_size),
            0
        );
        assert_eq!(std::mem::offset_of!(ModelLoadWorkspacePairRepr, load), 8);
        assert_eq!(
            std::mem::offset_of!(ModelLoadWorkspacePairRepr, workspace),
            24
        );

        assert_eq!(std::mem::size_of::<WorkspaceCapacityRepr>(), 40);
        assert_eq!(std::mem::align_of::<WorkspaceCapacityRepr>(), 8);
        assert_eq!(std::mem::offset_of!(WorkspaceCapacityRepr, struct_size), 0);
        assert_eq!(
            std::mem::offset_of!(WorkspaceCapacityRepr, served_window),
            8
        );
        assert_eq!(std::mem::offset_of!(WorkspaceCapacityRepr, seats), 16);
        assert_eq!(
            std::mem::offset_of!(WorkspaceCapacityRepr, seats_reserved),
            20
        );
        assert_eq!(
            std::mem::offset_of!(WorkspaceCapacityRepr, admission_padding),
            24
        );
        assert_eq!(std::mem::offset_of!(WorkspaceCapacityRepr, pool_blocks), 32);
    }

    #[test]
    fn abi9_tables_and_optional_wrapper_have_independent_layouts() {
        // ABI 18 appends the registry bitset at the old end, 224 -> 288; every earlier offset
        // below is unchanged (ADR-0012 amendment of 2026-10-04).
        assert_eq!(std::mem::size_of::<ModelArtifactLoadCapabilityRepr>(), 296);
        assert_eq!(std::mem::align_of::<ModelArtifactLoadCapabilityRepr>(), 8);
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadCapabilityRepr, struct_size),
            0
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadCapabilityRepr, profile),
            8
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadCapabilityRepr, manifest_version),
            192
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadCapabilityRepr, supported_encodings),
            200
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadCapabilityRepr, supported_schedule_classes),
            208
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadCapabilityRepr, max_chunk_bytes),
            216
        );
        assert_eq!(
            std::mem::offset_of!(
                ModelArtifactLoadCapabilityRepr,
                supported_registry_encodings
            ),
            224
        );
        // ABI 36 appends the asynchronous-step figures after the registry words.
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadCapabilityRepr, max_in_flight),
            288
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadCapabilityRepr, max_in_flight_per_seat),
            292
        );

        assert_eq!(std::mem::size_of::<ModelArtifactLoadApi>(), 88);
        assert_eq!(std::mem::align_of::<ModelArtifactLoadApi>(), 8);
        assert_eq!(std::mem::offset_of!(ModelArtifactLoadApi, struct_size), 0);
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadApi, get_model_load_capability),
            8
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadApi, begin_model_load),
            16
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadApi, write_model_chunk),
            24
        );
        assert_eq!(std::mem::offset_of!(ModelArtifactLoadApi, seal_model), 32);
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadApi, abort_model_load),
            40
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadApi, release_model),
            48
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadApi, attach_workspace),
            56
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadApi, get_workspace_capacity),
            64
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadApi, release_workspace),
            72
        );
        assert_eq!(
            std::mem::offset_of!(ModelArtifactLoadApi, install_source_parent),
            80
        );

        assert_eq!(
            std::mem::size_of::<OptionalApiTable<ModelArtifactLoadApi>>(),
            96
        );
        assert_eq!(
            std::mem::align_of::<OptionalApiTable<ModelArtifactLoadApi>>(),
            8
        );
        assert_eq!(
            std::mem::offset_of!(OptionalApiTable<ModelArtifactLoadApi>, present),
            0
        );
        assert_eq!(
            std::mem::offset_of!(OptionalApiTable<ModelArtifactLoadApi>, reserved),
            4
        );
        assert_eq!(
            std::mem::offset_of!(OptionalApiTable<ModelArtifactLoadApi>, table),
            8
        );

        assert_eq!(std::mem::size_of::<PluginTables>(), 2520);
        assert_eq!(std::mem::align_of::<PluginTables>(), 8);
        assert_eq!(std::mem::offset_of!(PluginTables, model_artifact_load), 920);
        assert_eq!(
            std::mem::offset_of!(PluginTables, opened_device_identity),
            1016
        );
        // **ABI 16 is the first bump that is not a pure append to `PluginTables`.** The accepted
        // ADR-0035 source-parent amendment appends `install_source_parent` *inside*
        // `ModelArtifactLoadApi` (offset 80; the table grows 80 -> 88), so every wrapper after it
        // moves by 8: `opened_device_identity` 1008 -> 1016 through `weight_streaming` 1256 ->
        // 1264, and the whole structure 1296 -> 1304. The exact version compare refuses an ABI 15
        // table, so no reader can see the old offsets under the new version. Until ABI 15 every
        // optional wrapper was appended in its turn and left every earlier offset unchanged.
        assert_eq!(
            std::mem::offset_of!(PluginTables, model_execution_state),
            1040
        );
        assert_eq!(std::mem::offset_of!(PluginTables, serving_support), 1160);
        assert_eq!(std::mem::offset_of!(PluginTables, model_step_rows), 1200);
        assert_eq!(
            std::mem::offset_of!(PluginTables, placement_capabilities),
            1224
        );
        // ABI 19 appends `get_cache_encodings` *inside* group 18's table (ADR-0039 amendment of
        // 2026-10-06; 32 -> 40 bytes), so the wrappers after it move by 8: `weight_streaming`
        // 1264 -> 1272, `model_encode` 1304 -> 1312, `tensor_graph` 1328 -> 1336, and the
        // structure 1360 -> 1368. The exact version compare refuses an ABI 18 table.
        assert_eq!(std::mem::offset_of!(PluginTables, weight_streaming), 1272);
        // **ABI 47 appends three words inside group 19's table** (ADR-0013 amendment of 2026-11-12
        // on unit tiers; 32 -> 56 bytes, its wrapper 40 -> 64), as ABI 16 and ABI 19 grew a table
        // in the middle, so every wrapper after `weight_streaming` moves by 24: the offsets
        // asserted below are the ones each ABI's comment names plus 24, and the structure grows
        // 2096 -> 2120. The exact version compare refuses an ABI 46 table.
        // ABI 17 is a pure append again (ADR-0043): group 20's wrapper lands at the old end.
        assert_eq!(std::mem::offset_of!(PluginTables, model_encode), 1336);
        // ABI 18 appends group 21's wrapper the same way (ADR-0045).
        assert_eq!(std::mem::offset_of!(PluginTables, tensor_graph), 1360);
        // ABI 20 appends group 22's wrapper at the old end, 1368; the structure grows by its 48
        // bytes to 1416 and every earlier offset is unchanged.
        // ABI 84 grows group 22's wrapper by its new word's 8 bytes: every offset after it moves by 8.
        assert_eq!(std::mem::offset_of!(PluginTables, speculative_verify), 1392);
        // ABI 92 grows group 22's wrapper by 8 bytes once more: every offset after it moves by 8.
        // ABI 21 appends group 23's wrapper at the old end, 1416; the structure grows by its 32
        // bytes to 1448 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, device_span), 1464);
        // ABI 22 appends group 24's wrapper at the old end, 1448; the structure grows by its 48
        // bytes to 1496 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, compute_precision), 1504);
        // ABI 23 appends group 25's wrapper at the old end, 1496; the structure grows by its 40
        // bytes to 1536 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, tensor_span), 1552);
        // ABI 24 appends group 26's wrapper at the old end, 1536; the structure grows by its 24
        // bytes to 1560 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, tensor_composition), 1592);
        // ABI 25 appends group 27's wrapper at the old end, 1560; the structure grows by its 24
        // bytes to 1584 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, tensor_exchange), 1616);
        // ABI 26 appends group 28's wrapper at the old end, 1584; the structure grows by its 48
        // bytes to 1632 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, cache_sharing), 1640);
        // ABI 27 appends group 29's wrapper at the old end, 1632; the structure grows by its 32
        // bytes to 1664 and every earlier offset is unchanged.
        assert_eq!(
            std::mem::offset_of!(PluginTables, recurrent_snapshots),
            1696
        );
        // ABI 28 appends group 30's wrapper at the old end, 1664; the structure grows by its 32
        // bytes to 1696 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, prefix_transfer), 1728);
        // ABI 30 appends group 31's wrapper at the old end, 1696; the structure grows by its 24
        // bytes to 1720 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, batched_prefill), 1760);
        // ABI 31 appends group 32's wrapper at the old end, 1720; the structure grows by its 40
        // bytes to 1760 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, speech_window), 1784);
        // ABI 32 appends group 33's wrapper at the old end, 1760; the structure grows by its 32
        // bytes to 1792 and every earlier offset is unchanged. ABI 33 appends one word to that
        // table, so the structure grows by 8 bytes to 1800 and no offset moves.
        assert_eq!(std::mem::offset_of!(PluginTables, greedy_rows), 1824);
        // ABI 35 appends group 34's wrapper at the old end, 1800; the structure grows by its 32
        // bytes to 1832 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, speech_synthesis), 1864);
        // ABI 36 appends group 35's wrapper at the old end, 1832; the structure grows by its 48
        // bytes to 1880 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, async_step), 1896);
        // ABI 38 appends group 36's wrapper at the old end, 1880; the structure grows by its 24
        // bytes to 1904 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, tower_attachment), 1944);
        // ABI 39 appends group 37's wrapper at the old end, 1904; the structure grows by its 24
        // bytes to 1928 and every earlier offset is unchanged.
        assert_eq!(
            std::mem::offset_of!(PluginTables, shared_graph_weights),
            1968
        );
        // ABI 41 appends group 38's wrapper at the old end, 1928; the structure grows by its 40
        // bytes to 1968 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, seat_lifecycle), 1992);
        // ABI 42 appends group 39's wrapper at the old end, 1968; the structure grows by its 24
        // bytes to 1992 and every earlier offset is unchanged.
        // ABI 53 appends `pin_seat` inside group 38's table (32 -> 40 bytes, its wrapper 40 -> 48), so every wrapper
        // after it moves by 8: `refusal_reason` 1992 -> 2000 through `seat_image` 2120 -> 2128, the structure 2160 -> 2168.
        assert_eq!(std::mem::offset_of!(PluginTables, refusal_reason), 2048);
        // ABI 43 appends group 40's wrapper at the old end, 1992; the structure grows by its 24
        // bytes to 2016 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, speech_batch), 2072);
        // ABI 44 appends group 41's wrapper at the old end, 2016; the structure grows by its 32
        // bytes to 2048 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, chained_greedy), 2096);
        // ABI 45 appends group 42's wrapper at the old end, 2048; the structure grows by its 32
        // bytes to 2080 and every earlier offset is unchanged.
        // ABI 70 appends `enqueue_step_picks` and `collect_step_picks` inside group 41's table (24 -> 40 bytes, its
        // wrapper 32 -> 48), so every wrapper after it moves by 16 and the structure grows 2352 -> 2368.
        assert_eq!(std::mem::offset_of!(PluginTables, sampled_rows), 2144);
        // ABI 46 appends two words to group 42's table (24 -> 40 bytes, its wrapper 32 -> 48), the
        // last wrapper, so the structure grows 2080 -> 2096 and every offset is unchanged.
        // ABI 49 appends group 43's wrapper at the old end, 2120; the structure grows by its 40
        // bytes to 2160 and every earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, seat_image), 2192);
        // ABI 54 appends group 44's wrapper at the old end, 2168; the structure grows by its 96 bytes to 2264 and every
        // earlier offset is unchanged.
        // ABI 59 appends `spill_prefix` inside group 28's table (40 -> 48 bytes, its wrapper 48 -> 56), so every wrapper
        // after it moves by 8: `recurrent_snapshots` 1664 -> 1672 through `prefix_transfer_async` 2184 -> 2192, the
        // structure 2280 -> 2288.
        assert_eq!(
            std::mem::offset_of!(PluginTables, prefix_transfer_async),
            2232
        );
        // ABI 66 appends group 46's wrapper at the old end, 2288; the structure grows by its 24 bytes to 2312 and every
        // earlier offset is unchanged.
        assert_eq!(std::mem::offset_of!(PluginTables, disk_directory), 2328);
        // ABI 67 appends group 47's wrapper at the old end, 2312; the structure grows by its 40 bytes to 2352.
        assert_eq!(std::mem::offset_of!(PluginTables, tensor_graph_async), 2352);
        // ABI 72 appends group 48's wrapper at the old end, 2368; the structure grows by its 24 bytes to 2392.
        assert_eq!(std::mem::offset_of!(PluginTables, prompt_chunk_run), 2392);
        // ABI 76 appends group 49's wrapper at the old end, 2392; the structure grows by its 24 bytes to 2416.
        assert_eq!(std::mem::offset_of!(PluginTables, region_lending), 2416);
        // ABI 78 appends group 50's wrapper at the old end, 2416; the structure grows by its 24 bytes to 2440, and by
        // ABI 79's word in that wrapper to 2448.
        assert_eq!(std::mem::offset_of!(PluginTables, step_side_rows), 2440);
        // ABI 87 appends group 51's wrapper at the old end, 2464; the structure grows by its 48 bytes to 2512.
        assert_eq!(std::mem::offset_of!(PluginTables, speech_patches), 2472);
    }

    /// Group 51's table and representations, by size, alignment and every field offset (ABI 87).
    #[test]
    fn speech_patches_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<SpeechPatchesApi>(), 40);
        assert_eq!(offset_of!(SpeechPatchesApi, get_speech_patches), 8);
        assert_eq!(offset_of!(SpeechPatchesApi, encode_reference), 16);
        assert_eq!(offset_of!(SpeechPatchesApi, prefill_speech), 24);
        assert_eq!(offset_of!(SpeechPatchesApi, step_speech_rows), 32);
        assert_eq!(size_of::<OptionalApiTable<SpeechPatchesApi>>(), 48);
        assert_eq!(offset_of!(OptionalApiTable<SpeechPatchesApi>, table), 8);
        assert_eq!(size_of::<SpeechPatchesInfoRepr>(), 88);
        assert_eq!(align_of::<SpeechPatchesInfoRepr>(), 8);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, out_sample_rate), 8);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, patch_samples), 12);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, patch_frames), 16);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, latent_width), 20);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, reference_sample_rate), 24);
        assert_eq!(
            offset_of!(SpeechPatchesInfoRepr, reference_patch_samples),
            28
        );
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, max_patches), 32);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, max_positions), 36);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, max_steps), 40);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, default_steps), 44);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, default_cfg), 48);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, default_min_patches), 52);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, text_vocab), 56);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, audio_start), 60);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, audio_end), 64);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, ref_start), 68);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, ref_end), 72);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, max_prompt_positions), 76);
        assert_eq!(offset_of!(SpeechPatchesInfoRepr, stream_state_bytes), 80);
        assert_eq!(size_of::<SpeechPositionRepr>(), 8);
        assert_eq!(offset_of!(SpeechPositionRepr, value), 4);
        assert_eq!(size_of::<SpeechFlowStepRepr>(), 16);
        assert_eq!(offset_of!(SpeechFlowStepRepr, dt), 4);
        assert_eq!(offset_of!(SpeechFlowStepRepr, guided), 8);
        assert_eq!(offset_of!(SpeechFlowStepRepr, reserved), 12);
        assert_eq!(size_of::<SpeechPrefillRepr>(), 72);
        assert_eq!(offset_of!(SpeechPrefillRepr, positions), 8);
        assert_eq!(offset_of!(SpeechPrefillRepr, latents), 24);
        assert_eq!(offset_of!(SpeechPrefillRepr, flow), 40);
        assert_eq!(offset_of!(SpeechPrefillRepr, cfg), 56);
        assert_eq!(offset_of!(SpeechPrefillRepr, min_patches), 60);
        assert_eq!(offset_of!(SpeechPrefillRepr, max_patches), 64);
        assert_eq!(offset_of!(SpeechPrefillRepr, reserved), 68);
        assert_eq!(size_of::<SpeechPrefillRowRepr>(), 80);
        assert_eq!(offset_of!(SpeechPrefillRowRepr, reserved), 4);
        assert_eq!(offset_of!(SpeechPrefillRowRepr, prompt), 8);
        assert_eq!(size_of::<SpeechPrefillAnswerRepr>(), 8);
        assert_eq!(offset_of!(SpeechPrefillAnswerRepr, reserved), 4);
        assert_eq!(size_of::<SpeechStepRowRepr>(), 24);
        assert_eq!(offset_of!(SpeechStepRowRepr, patch), 4);
        assert_eq!(offset_of!(SpeechStepRowRepr, noise), 8);
        assert_eq!(size_of::<SpeechStepAnswerRepr>(), 16);
        assert_eq!(align_of::<SpeechStepAnswerRepr>(), 8);
        assert_eq!(offset_of!(SpeechStepAnswerRepr, stop), 8);
        assert_eq!(offset_of!(SpeechStepAnswerRepr, status), 12);
    }

    /// Group 33's representation and table, by size, alignment and every field offset (ABI 32).
    #[test]
    fn greedy_rows_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<GreedyPickRepr>(), 16);
        assert_eq!(align_of::<GreedyPickRepr>(), 4);
        assert_eq!(offset_of!(GreedyPickRepr, token), 0);
        assert_eq!(offset_of!(GreedyPickRepr, candidates), 4);
        assert_eq!(offset_of!(GreedyPickRepr, value), 8);
        assert_eq!(offset_of!(GreedyPickRepr, reserved), 12);
        // ABI 33 appends `verify_greedy` to the table: 24 -> 32 bytes, the wrapper 32 -> 40.
        assert_eq!(size_of::<GreedyRowsApi>(), 32);
        assert_eq!(offset_of!(GreedyRowsApi, step_greedy), 8);
        assert_eq!(offset_of!(GreedyRowsApi, prefill_greedy), 16);
        assert_eq!(offset_of!(GreedyRowsApi, verify_greedy), 24);
        assert_eq!(size_of::<OptionalApiTable<GreedyRowsApi>>(), 40);
        assert_eq!(offset_of!(OptionalApiTable<GreedyRowsApi>, table), 8);
    }

    /// Group 34's representations and table, by size, alignment and every field offset (ABI 35).
    #[test]
    fn speech_synthesis_representations_are_laid_out_as_the_contract_states() {
        use crate::plugin::repr::{SynthesisRequestRepr, VoiceInfoRepr};
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<VoiceInfoRepr>(), 64);
        assert_eq!(align_of::<VoiceInfoRepr>(), 8);
        assert_eq!(offset_of!(VoiceInfoRepr, sample_rate), 8);
        assert_eq!(offset_of!(VoiceInfoRepr, id_count), 12);
        assert_eq!(offset_of!(VoiceInfoRepr, max_ids), 16);
        assert_eq!(offset_of!(VoiceInfoRepr, max_frames_per_id), 20);
        assert_eq!(offset_of!(VoiceInfoRepr, hop), 24);
        assert_eq!(offset_of!(VoiceInfoRepr, max_in_flight), 28);
        assert_eq!(offset_of!(VoiceInfoRepr, working_set_bytes), 32);
        assert_eq!(offset_of!(VoiceInfoRepr, noise_scale_default), 40);
        assert_eq!(offset_of!(VoiceInfoRepr, length_scale_default), 44);
        assert_eq!(offset_of!(VoiceInfoRepr, noise_w_default), 48);
        assert_eq!(offset_of!(VoiceInfoRepr, length_scale_min), 52);
        assert_eq!(offset_of!(VoiceInfoRepr, length_scale_max), 56);
        assert_eq!(offset_of!(VoiceInfoRepr, reserved), 60);
        assert_eq!(size_of::<SynthesisRequestRepr>(), 48);
        assert_eq!(align_of::<SynthesisRequestRepr>(), 8);
        assert_eq!(offset_of!(SynthesisRequestRepr, ids), 8);
        assert_eq!(offset_of!(SynthesisRequestRepr, noise_scale), 24);
        assert_eq!(offset_of!(SynthesisRequestRepr, length_scale), 28);
        assert_eq!(offset_of!(SynthesisRequestRepr, noise_w), 32);
        assert_eq!(offset_of!(SynthesisRequestRepr, reserved), 36);
        assert_eq!(offset_of!(SynthesisRequestRepr, seed), 40);
        assert_eq!(size_of::<SpeechSynthesisApi>(), 24);
        assert_eq!(offset_of!(SpeechSynthesisApi, get_voice), 8);
        assert_eq!(offset_of!(SpeechSynthesisApi, synthesize), 16);
        assert_eq!(size_of::<OptionalApiTable<SpeechSynthesisApi>>(), 32);
        assert_eq!(offset_of!(OptionalApiTable<SpeechSynthesisApi>, table), 8);
    }

    /// Group 35's representation and table, by size, alignment and every field offset (ABI 36).
    #[test]
    fn async_step_representations_are_laid_out_as_the_contract_states() {
        use crate::plugin::repr::StepStateRepr;
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<StepStateRepr>(), 16);
        assert_eq!(align_of::<StepStateRepr>(), 8);
        assert_eq!(offset_of!(StepStateRepr, state), 8);
        assert_eq!(offset_of!(StepStateRepr, code), 12);
        assert_eq!(size_of::<AsyncStepApi>(), 40);
        assert_eq!(offset_of!(AsyncStepApi, enqueue_step_rows), 8);
        assert_eq!(offset_of!(AsyncStepApi, enqueue_encode_features), 16);
        assert_eq!(offset_of!(AsyncStepApi, poll_step), 24);
        assert_eq!(offset_of!(AsyncStepApi, collect_step), 32);
        assert_eq!(size_of::<OptionalApiTable<AsyncStepApi>>(), 48);
        assert_eq!(offset_of!(OptionalApiTable<AsyncStepApi>, table), 8);
    }

    /// Group 36's table, by size, alignment and every field offset (ABI 38).
    #[test]
    fn tower_attachment_table_is_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<TowerAttachmentApi>(), 16);
        assert_eq!(align_of::<TowerAttachmentApi>(), 8);
        assert_eq!(offset_of!(TowerAttachmentApi, attach_tower), 8);
        assert_eq!(size_of::<OptionalApiTable<TowerAttachmentApi>>(), 24);
        assert_eq!(offset_of!(OptionalApiTable<TowerAttachmentApi>, table), 8);
    }

    /// Group 37's table, by size, alignment and every field offset (ABI 39).
    #[test]
    fn shared_graph_weights_table_is_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<SharedGraphWeightsApi>(), 16);
        assert_eq!(align_of::<SharedGraphWeightsApi>(), 8);
        assert_eq!(offset_of!(SharedGraphWeightsApi, share_graph_weights), 8);
        assert_eq!(size_of::<OptionalApiTable<SharedGraphWeightsApi>>(), 24);
        assert_eq!(
            offset_of!(OptionalApiTable<SharedGraphWeightsApi>, table),
            8
        );
    }

    /// Group 38's representations and table, by size, alignment and every field offset (ABI 41).
    #[test]
    fn seat_lifecycle_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<SeatAcquireRepr>(), 16);
        assert_eq!(align_of::<SeatAcquireRepr>(), 8);
        assert_eq!(offset_of!(SeatAcquireRepr, seat), 8);
        assert_eq!(offset_of!(SeatAcquireRepr, exhausted), 12);
        assert_eq!(size_of::<SeatSupplyRepr>(), 40);
        assert_eq!(align_of::<SeatSupplyRepr>(), 8);
        assert_eq!(offset_of!(SeatSupplyRepr, free_seats), 8);
        assert_eq!(offset_of!(SeatSupplyRepr, id_bound), 16);
        assert_eq!(offset_of!(SeatSupplyRepr, seat_acquire_bytes), 24);
        assert_eq!(offset_of!(SeatSupplyRepr, reserved), 32);
        // ABI 53 appends `pin_seat`: 32 -> 40 bytes, the wrapper 40 -> 48.
        assert_eq!(size_of::<SeatLifecycleApi>(), 48);
        assert_eq!(align_of::<SeatLifecycleApi>(), 8);
        assert_eq!(offset_of!(SeatLifecycleApi, acquire_seat), 8);
        assert_eq!(offset_of!(SeatLifecycleApi, retire_seat), 16);
        assert_eq!(offset_of!(SeatLifecycleApi, get_seat_supply), 24);
        assert_eq!(offset_of!(SeatLifecycleApi, pin_seat), 32);
        // ABI 56 appends `spill_seat`: 40 -> 48 bytes, the wrapper 48 -> 56.
        assert_eq!(offset_of!(SeatLifecycleApi, spill_seat), 40);
        assert_eq!(size_of::<OptionalApiTable<SeatLifecycleApi>>(), 56);
        assert_eq!(offset_of!(OptionalApiTable<SeatLifecycleApi>, table), 8);
    }

    /// Group 39's representation and table, by size, alignment and every field offset (ABI 42).
    #[test]
    fn refusal_reason_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<RefusalReasonRepr>(), 272);
        assert_eq!(align_of::<RefusalReasonRepr>(), 8);
        assert_eq!(offset_of!(RefusalReasonRepr, code), 8);
        assert_eq!(offset_of!(RefusalReasonRepr, detail_len), 12);
        assert_eq!(offset_of!(RefusalReasonRepr, detail), 16);
        assert_eq!(size_of::<RefusalReasonApi>(), 16);
        assert_eq!(align_of::<RefusalReasonApi>(), 8);
        assert_eq!(offset_of!(RefusalReasonApi, get_refusal_reason), 8);
        assert_eq!(size_of::<OptionalApiTable<RefusalReasonApi>>(), 24);
        assert_eq!(offset_of!(OptionalApiTable<RefusalReasonApi>, table), 8);
    }

    /// Group 40's representation and table, by size, alignment and every field offset (ABI 43).
    #[test]
    fn speech_batch_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<SynthesisAnswerRepr>(), 16);
        assert_eq!(align_of::<SynthesisAnswerRepr>(), 8);
        assert_eq!(offset_of!(SynthesisAnswerRepr, written), 0);
        assert_eq!(offset_of!(SynthesisAnswerRepr, status), 8);
        assert_eq!(offset_of!(SynthesisAnswerRepr, reserved), 12);
        assert_eq!(size_of::<SpeechBatchApi>(), 16);
        assert_eq!(align_of::<SpeechBatchApi>(), 8);
        assert_eq!(offset_of!(SpeechBatchApi, synthesize_rows), 8);
        assert_eq!(size_of::<OptionalApiTable<SpeechBatchApi>>(), 24);
        assert_eq!(offset_of!(OptionalApiTable<SpeechBatchApi>, table), 8);
    }

    /// Group 41's representation and table, by size, alignment and every field offset (ABI 44).
    #[test]
    fn chained_greedy_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<ChainedStepRepr>(), 32);
        assert_eq!(align_of::<ChainedStepRepr>(), 8);
        assert_eq!(offset_of!(ChainedStepRepr, struct_size), 0);
        assert_eq!(offset_of!(ChainedStepRepr, slot), 8);
        assert_eq!(offset_of!(ChainedStepRepr, token), 12);
        assert_eq!(offset_of!(ChainedStepRepr, position), 16);
        assert_eq!(offset_of!(ChainedStepRepr, token_source), 24);
        assert_eq!(offset_of!(ChainedStepRepr, reserved), 28);
        assert_eq!(size_of::<ChainedGreedyApi>(), 40);
        assert_eq!(align_of::<ChainedGreedyApi>(), 8);
        assert_eq!(offset_of!(ChainedGreedyApi, enqueue_step_greedy), 8);
        assert_eq!(offset_of!(ChainedGreedyApi, collect_step_greedy), 16);
        // ABI 70's two words, appended
        assert_eq!(offset_of!(ChainedGreedyApi, enqueue_step_picks), 24);
        assert_eq!(offset_of!(ChainedGreedyApi, collect_step_picks), 32);
        assert_eq!(size_of::<OptionalApiTable<ChainedGreedyApi>>(), 48);
        assert_eq!(offset_of!(OptionalApiTable<ChainedGreedyApi>, table), 8);
    }

    /// Group 42's representations and table, by size, alignment and every field offset (ABI 45).
    #[test]
    fn sampled_rows_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<SamplingParamsRepr>(), 32);
        assert_eq!(align_of::<SamplingParamsRepr>(), 8);
        assert_eq!(offset_of!(SamplingParamsRepr, temperature), 0);
        assert_eq!(offset_of!(SamplingParamsRepr, top_p), 4);
        assert_eq!(offset_of!(SamplingParamsRepr, top_k), 8);
        assert_eq!(offset_of!(SamplingParamsRepr, soft_cap), 12);
        assert_eq!(offset_of!(SamplingParamsRepr, seed), 16);
        assert_eq!(offset_of!(SamplingParamsRepr, position), 24);
        assert_eq!(size_of::<SampledPickRepr>(), 16);
        assert_eq!(align_of::<SampledPickRepr>(), 4);
        assert_eq!(offset_of!(SampledPickRepr, token), 0);
        assert_eq!(offset_of!(SampledPickRepr, candidates), 4);
        assert_eq!(offset_of!(SampledPickRepr, draws), 8);
        assert_eq!(offset_of!(SampledPickRepr, reserved), 12);
        assert_eq!(size_of::<SampledRowsApi>(), 40);
        assert_eq!(align_of::<SampledRowsApi>(), 8);
        assert_eq!(offset_of!(SampledRowsApi, step_sampled), 8);
        assert_eq!(offset_of!(SampledRowsApi, verify_sampled), 16);
        assert_eq!(offset_of!(SampledRowsApi, verify_speculative), 24);
        assert_eq!(offset_of!(SampledRowsApi, draft_sampled), 32);
        assert_eq!(size_of::<OptionalApiTable<SampledRowsApi>>(), 48);
        assert_eq!(size_of::<DraftProposalRepr>(), 136);
        assert_eq!(align_of::<DraftProposalRepr>(), 4);
        assert_eq!(offset_of!(DraftProposalRepr, token), 0);
        assert_eq!(offset_of!(DraftProposalRepr, count), 4);
        assert_eq!(offset_of!(DraftProposalRepr, ids), 8);
        assert_eq!(offset_of!(DraftProposalRepr, scores), 72);
        assert_eq!(size_of::<SpeculativePickRepr>(), 16);
        assert_eq!(align_of::<SpeculativePickRepr>(), 4);
        assert_eq!(offset_of!(SpeculativePickRepr, token), 0);
        assert_eq!(offset_of!(SpeculativePickRepr, verdict), 4);
        assert_eq!(offset_of!(SpeculativePickRepr, candidates), 8);
        assert_eq!(offset_of!(SpeculativePickRepr, reserved), 12);
        assert_eq!(offset_of!(OptionalApiTable<SampledRowsApi>, table), 8);
    }

    /// Group 43's representations and table, by size, alignment and every field offset (ABI 49).
    #[test]
    fn seat_image_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<SeatImageRepr>(), 120);
        assert_eq!(align_of::<SeatImageRepr>(), 8);
        assert_eq!(offset_of!(SeatImageRepr, struct_size), 0);
        assert_eq!(offset_of!(SeatImageRepr, seat), 8);
        assert_eq!(offset_of!(SeatImageRepr, start), 80);
        assert_eq!(offset_of!(SeatImageRepr, len), 88);
        assert_eq!(offset_of!(SeatImageRepr, offset), 96);
        assert_eq!(offset_of!(SeatImageRepr, image_bytes), 104);
        assert_eq!(offset_of!(SeatImageRepr, flags), 112);
        assert_eq!(offset_of!(SeatImageRepr, reserved), 116);
        assert_eq!(size_of::<SeatImageAnswerRepr>(), 24);
        assert_eq!(align_of::<SeatImageAnswerRepr>(), 8);
        assert_eq!(offset_of!(SeatImageAnswerRepr, struct_size), 0);
        assert_eq!(offset_of!(SeatImageAnswerRepr, positions), 8);
        assert_eq!(offset_of!(SeatImageAnswerRepr, exhausted), 16);
        assert_eq!(offset_of!(SeatImageAnswerRepr, reserved), 20);
        assert_eq!(size_of::<SeatImageLimitsRepr>(), 48);
        assert_eq!(align_of::<SeatImageLimitsRepr>(), 8);
        assert_eq!(offset_of!(SeatImageLimitsRepr, struct_size), 0);
        assert_eq!(offset_of!(SeatImageLimitsRepr, window_bytes), 8);
        assert_eq!(offset_of!(SeatImageLimitsRepr, max_image_bytes), 16);
        assert_eq!(offset_of!(SeatImageLimitsRepr, ranged), 24);
        assert_eq!(offset_of!(SeatImageLimitsRepr, carries_drafter), 28);
        assert_eq!(offset_of!(SeatImageLimitsRepr, seat_reads_unfenced), 32);
        assert_eq!(offset_of!(SeatImageLimitsRepr, host_tier_reachable), 36);
        assert_eq!(offset_of!(SeatImageLimitsRepr, reserved), 40);
        assert_eq!(size_of::<SeatImageApi>(), 32);
        assert_eq!(align_of::<SeatImageApi>(), 8);
        assert_eq!(offset_of!(SeatImageApi, export_seat), 8);
        assert_eq!(offset_of!(SeatImageApi, import_seat), 16);
        assert_eq!(offset_of!(SeatImageApi, get_seat_image_limits), 24);
        assert_eq!(size_of::<OptionalApiTable<SeatImageApi>>(), 40);
        assert_eq!(offset_of!(OptionalApiTable<SeatImageApi>, table), 8);
    }

    /// Group 44's representations and table, by size, alignment and every field offset (ABI 54).
    #[test]
    fn prefix_transfer_async_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<TransferSegmentRepr>(), 24);
        assert_eq!(align_of::<TransferSegmentRepr>(), 8);
        assert_eq!(offset_of!(TransferSegmentRepr, region), 0);
        assert_eq!(offset_of!(TransferSegmentRepr, offset), 8);
        assert_eq!(offset_of!(TransferSegmentRepr, length), 16);
        assert_eq!(size_of::<TransferStateRepr>(), 32);
        assert_eq!(offset_of!(TransferStateRepr, state), 8);
        assert_eq!(offset_of!(TransferStateRepr, code), 12);
        assert_eq!(offset_of!(TransferStateRepr, bytes_moved), 16);
        assert_eq!(offset_of!(TransferStateRepr, reserved), 24);
        // ABI 55 appends the window's offset and length: 40 -> 56 bytes.
        assert_eq!(size_of::<TransferAnswerRepr>(), 56);
        assert_eq!(offset_of!(TransferAnswerRepr, kind), 8);
        assert_eq!(offset_of!(TransferAnswerRepr, landed), 12);
        assert_eq!(offset_of!(TransferAnswerRepr, image_bytes), 16);
        assert_eq!(offset_of!(TransferAnswerRepr, positions), 24);
        assert_eq!(offset_of!(TransferAnswerRepr, offset), 32);
        assert_eq!(offset_of!(TransferAnswerRepr, length), 40);
        assert_eq!(offset_of!(TransferAnswerRepr, reserved), 48);
        // ABI 60 appends the import windows a seat may have in flight: 56 -> 64 bytes.
        assert_eq!(size_of::<TransferAsyncLimitsRepr>(), 64);
        assert_eq!(offset_of!(TransferAsyncLimitsRepr, max_in_flight), 8);
        assert_eq!(offset_of!(TransferAsyncLimitsRepr, alignment), 16);
        assert_eq!(offset_of!(TransferAsyncLimitsRepr, max_segments), 24);
        assert_eq!(offset_of!(TransferAsyncLimitsRepr, max_segment_bytes), 32);
        assert_eq!(
            offset_of!(TransferAsyncLimitsRepr, max_registered_bytes),
            40
        );
        assert_eq!(
            offset_of!(TransferAsyncLimitsRepr, max_import_windows_per_seat),
            48
        );
        assert_eq!(offset_of!(TransferAsyncLimitsRepr, reserved), 56);
        assert_eq!(size_of::<PrefixTransferAsyncApi>(), 88);
        assert_eq!(offset_of!(PrefixTransferAsyncApi, register_region), 8);
        assert_eq!(offset_of!(PrefixTransferAsyncApi, unregister_region), 16);
        assert_eq!(
            offset_of!(PrefixTransferAsyncApi, enqueue_export_prefix),
            24
        );
        assert_eq!(
            offset_of!(PrefixTransferAsyncApi, enqueue_import_prefix),
            32
        );
        assert_eq!(offset_of!(PrefixTransferAsyncApi, enqueue_export_seat), 40);
        assert_eq!(offset_of!(PrefixTransferAsyncApi, enqueue_import_seat), 48);
        assert_eq!(offset_of!(PrefixTransferAsyncApi, poll_transfer), 56);
        assert_eq!(offset_of!(PrefixTransferAsyncApi, cancel_transfer), 64);
        assert_eq!(offset_of!(PrefixTransferAsyncApi, collect_transfer), 72);
        assert_eq!(
            offset_of!(PrefixTransferAsyncApi, get_transfer_async_limits),
            80
        );
        assert_eq!(size_of::<OptionalApiTable<PrefixTransferAsyncApi>>(), 96);
        assert_eq!(
            offset_of!(OptionalApiTable<PrefixTransferAsyncApi>, table),
            8
        );
    }

    /// Group 46's representation and table, by size, alignment and every field offset (ABI 66).
    #[test]
    fn disk_directory_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<DiskDirectoryRepr>(), 1040);
        assert_eq!(align_of::<DiskDirectoryRepr>(), 8);
        assert_eq!(offset_of!(DiskDirectoryRepr, struct_size), 0);
        assert_eq!(offset_of!(DiskDirectoryRepr, directory_len), 8);
        assert_eq!(offset_of!(DiskDirectoryRepr, reserved), 12);
        assert_eq!(offset_of!(DiskDirectoryRepr, directory), 16);
        assert_eq!(DiskDirectoryRepr::DIRECTORY_CAPACITY, 1024);
        assert_eq!(size_of::<DiskDirectoryApi>(), 16);
        assert_eq!(offset_of!(DiskDirectoryApi, set_disk_directory), 8);
        assert_eq!(size_of::<OptionalApiTable<DiskDirectoryApi>>(), 24);
        assert_eq!(offset_of!(OptionalApiTable<DiskDirectoryApi>, table), 8);
    }

    /// Group 48's table, by size, alignment and every field offset (ABI 72).
    #[test]
    fn prompt_chunk_run_table_is_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<PromptChunkRunApi>(), 16);
        assert_eq!(align_of::<PromptChunkRunApi>(), 8);
        assert_eq!(offset_of!(PromptChunkRunApi, prefill_chunk_run), 8);
        assert_eq!(size_of::<OptionalApiTable<PromptChunkRunApi>>(), 24);
        assert_eq!(offset_of!(OptionalApiTable<PromptChunkRunApi>, table), 8);
    }

    /// Group 49's table and answer, by size, alignment and every field offset (ABI 76).
    #[test]
    fn region_lending_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<RegionLendingApi>(), 16);
        assert_eq!(align_of::<RegionLendingApi>(), 8);
        assert_eq!(offset_of!(RegionLendingApi, lend_region), 8);
        assert_eq!(size_of::<OptionalApiTable<RegionLendingApi>>(), 24);
        assert_eq!(offset_of!(OptionalApiTable<RegionLendingApi>, table), 8);
        assert_eq!(size_of::<LentRegionRepr>(), 32);
        assert_eq!(align_of::<LentRegionRepr>(), 8);
        assert_eq!(offset_of!(LentRegionRepr, region), 8);
        assert_eq!(offset_of!(LentRegionRepr, address), 16);
        assert_eq!(offset_of!(LentRegionRepr, bytes), 24);
    }

    /// Group 50's table and payload, by size, alignment and every field offset (ABI 78).
    #[test]
    fn step_side_rows_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<StepSideRowsApi>(), 24);
        assert_eq!(align_of::<StepSideRowsApi>(), 8);
        assert_eq!(offset_of!(StepSideRowsApi, stage_side_rows), 8);
        // ABI 79 appends `stage_side_rows_behind`; the table and its wrapper grow by its 8 bytes
        assert_eq!(offset_of!(StepSideRowsApi, stage_side_rows_behind), 16);
        assert_eq!(size_of::<OptionalApiTable<StepSideRowsApi>>(), 32);
        assert_eq!(offset_of!(OptionalApiTable<StepSideRowsApi>, table), 8);
        assert_eq!(size_of::<StepSideRowsRepr>(), 48);
        assert_eq!(align_of::<StepSideRowsRepr>(), 8);
        assert_eq!(offset_of!(StepSideRowsRepr, rows), 8);
        assert_eq!(offset_of!(StepSideRowsRepr, bytes), 24);
        assert_eq!(offset_of!(StepSideRowsRepr, heads), 40);
        assert_eq!(offset_of!(StepSideRowsRepr, row_bytes), 44);
    }

    /// Group 47's table, by size, alignment and every field offset (ABI 67).
    #[test]
    fn tensor_graph_async_table_is_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<TensorGraphAsyncApi>(), 32);
        assert_eq!(align_of::<TensorGraphAsyncApi>(), 8);
        assert_eq!(offset_of!(TensorGraphAsyncApi, enqueue_graph), 8);
        assert_eq!(offset_of!(TensorGraphAsyncApi, poll_graph), 16);
        assert_eq!(offset_of!(TensorGraphAsyncApi, collect_graph), 24);
        assert_eq!(size_of::<OptionalApiTable<TensorGraphAsyncApi>>(), 40);
        assert_eq!(offset_of!(OptionalApiTable<TensorGraphAsyncApi>, table), 8);
    }

    /// Group 31's representation and table, and the widened capability blob, by size, alignment
    /// and every field offset (ABI 30; `prompt_end` appended by ABI 48).
    #[test]
    fn batched_prefill_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<PrefillChunkRepr>(), 48);
        assert_eq!(align_of::<PrefillChunkRepr>(), 8);
        assert_eq!(offset_of!(PrefillChunkRepr, slot), 8);
        assert_eq!(offset_of!(PrefillChunkRepr, decides), 12);
        assert_eq!(offset_of!(PrefillChunkRepr, first_position), 16);
        assert_eq!(offset_of!(PrefillChunkRepr, tokens), 24);
        assert_eq!(offset_of!(PrefillChunkRepr, prompt_end), 40);
        assert_eq!(size_of::<BatchedPrefillApi>(), 16);
        assert_eq!(offset_of!(BatchedPrefillApi, prefill_rows), 8);
        assert_eq!(size_of::<OptionalApiTable<BatchedPrefillApi>>(), 24);
        assert_eq!(offset_of!(OptionalApiTable<BatchedPrefillApi>, table), 8);
        // The capability blob's predicate mask is a `u64` from ABI 30 on, two from ABI 87 on.
        assert_eq!(size_of::<CapabilityBlobRepr>(), 32);
        assert_eq!(offset_of!(CapabilityBlobRepr, predicates), 8);
        assert_eq!(offset_of!(CapabilityBlobRepr, predicates_high), 16);
        assert_eq!(offset_of!(CapabilityBlobRepr, compliance_scopes), 24);
        assert_eq!(offset_of!(CapabilityBlobRepr, reserved), 28);
    }

    /// Group 32's representations and table, by size, alignment and every field offset (ABI 31; the
    /// split reserved words since ABI 37).
    #[test]
    fn speech_window_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<FeatureWindowRepr>(), 40);
        assert_eq!(align_of::<FeatureWindowRepr>(), 8);
        assert_eq!(offset_of!(FeatureWindowRepr, bins), 8);
        assert_eq!(offset_of!(FeatureWindowRepr, frames), 12);
        assert_eq!(offset_of!(FeatureWindowRepr, frames_data), 16);
        // ABI 37: the reserved word is `flags`, `grid_width` and `grid_height`.
        assert_eq!(offset_of!(FeatureWindowRepr, flags), 32);
        assert_eq!(offset_of!(FeatureWindowRepr, grid_width), 36);
        assert_eq!(offset_of!(FeatureWindowRepr, grid_height), 38);
        assert_eq!(size_of::<CrossRegionRepr>(), 40);
        assert_eq!(align_of::<CrossRegionRepr>(), 8);
        assert_eq!(offset_of!(CrossRegionRepr, needs_cross), 8);
        assert_eq!(offset_of!(CrossRegionRepr, bins), 12);
        assert_eq!(offset_of!(CrossRegionRepr, frames), 16);
        assert_eq!(offset_of!(CrossRegionRepr, cross_positions), 20);
        assert_eq!(offset_of!(CrossRegionRepr, bytes), 24);
        // ABI 37: the reserved word is `flags` and `row_width`.
        assert_eq!(offset_of!(CrossRegionRepr, flags), 32);
        assert_eq!(offset_of!(CrossRegionRepr, row_width), 36);
        assert_eq!(size_of::<SpeechWindowApi>(), 32);
        assert_eq!(offset_of!(SpeechWindowApi, encode_features), 8);
        assert_eq!(offset_of!(SpeechWindowApi, get_cross_region), 16);
        assert_eq!(offset_of!(SpeechWindowApi, drop_cross), 24);
        assert_eq!(size_of::<OptionalApiTable<SpeechWindowApi>>(), 40);
        assert_eq!(offset_of!(OptionalApiTable<SpeechWindowApi>, table), 8);
    }

    /// Group 30's representation and table, by size, alignment and every field offset (ABI 28).
    #[test]
    fn prefix_transfer_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<PrefixTransferRepr>(), 128);
        assert_eq!(align_of::<PrefixTransferRepr>(), 8);
        assert_eq!(offset_of!(PrefixTransferRepr, share), 8);
        assert_eq!(offset_of!(PrefixTransferRepr, offset), 112);
        assert_eq!(offset_of!(PrefixTransferRepr, image_bytes), 120);
        assert_eq!(size_of::<PrefixTransferApi>(), 24);
        assert_eq!(offset_of!(PrefixTransferApi, export_prefix), 8);
        assert_eq!(offset_of!(PrefixTransferApi, import_prefix), 16);
        assert_eq!(size_of::<OptionalApiTable<PrefixTransferApi>>(), 32);
        assert_eq!(offset_of!(OptionalApiTable<PrefixTransferApi>, table), 8);
    }

    /// Group 29's representation and table, by size, alignment and every field offset (ABI 27).
    #[test]
    fn recurrent_snapshots_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<SnapshotStoreRepr>(), 48);
        assert_eq!(align_of::<SnapshotStoreRepr>(), 8);
        assert_eq!(offset_of!(SnapshotStoreRepr, page_bytes), 8);
        assert_eq!(offset_of!(SnapshotStoreRepr, pages), 16);
        assert_eq!(offset_of!(SnapshotStoreRepr, held), 24);
        assert_eq!(offset_of!(SnapshotStoreRepr, grid_positions), 32);
        assert_eq!(offset_of!(SnapshotStoreRepr, residence), 40);
        assert_eq!(offset_of!(SnapshotStoreRepr, flags), 44);
        assert_eq!(size_of::<RecurrentSnapshotsApi>(), 24);
        assert_eq!(offset_of!(RecurrentSnapshotsApi, set_snapshot_budget), 8);
        assert_eq!(offset_of!(RecurrentSnapshotsApi, get_snapshot_store), 16);
        assert_eq!(size_of::<OptionalApiTable<RecurrentSnapshotsApi>>(), 32);
        assert_eq!(
            offset_of!(OptionalApiTable<RecurrentSnapshotsApi>, table),
            8
        );
    }

    /// Group 28's representation and table, by size, alignment and every field offset (ABI 26).
    #[test]
    fn cache_sharing_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<PrefixShareRepr>(), 104);
        assert_eq!(align_of::<PrefixShareRepr>(), 8);
        assert_eq!(offset_of!(PrefixShareRepr, security), 8);
        assert_eq!(offset_of!(PrefixShareRepr, device_incarnation), 24);
        assert_eq!(offset_of!(PrefixShareRepr, model), 32);
        assert_eq!(offset_of!(PrefixShareRepr, workspace), 48);
        assert_eq!(offset_of!(PrefixShareRepr, slot), 64);
        assert_eq!(offset_of!(PrefixShareRepr, scope), 68);
        assert_eq!(offset_of!(PrefixShareRepr, handle), 72);
        assert_eq!(offset_of!(PrefixShareRepr, positions), 80);
        assert_eq!(offset_of!(PrefixShareRepr, owner_tenant), 88);
        assert_eq!(offset_of!(PrefixShareRepr, owner_context), 96);
        // ABI 59 appends `spill_prefix`: 40 -> 48 bytes, the wrapper 48 -> 56.
        assert_eq!(size_of::<CacheSharingApi>(), 48);
        assert_eq!(offset_of!(CacheSharingApi, publish_prefix), 8);
        assert_eq!(offset_of!(CacheSharingApi, attach_prefix), 16);
        assert_eq!(offset_of!(CacheSharingApi, drop_prefix), 24);
        assert_eq!(offset_of!(CacheSharingApi, get_prefix_holding), 32);
        assert_eq!(offset_of!(CacheSharingApi, spill_prefix), 40);
        assert_eq!(size_of::<PrefixHoldingRepr>(), 24);
        assert_eq!(offset_of!(PrefixHoldingRepr, handle_freeable), 8);
        assert_eq!(offset_of!(PrefixHoldingRepr, seat_freeable), 16);
        assert_eq!(size_of::<OptionalApiTable<CacheSharingApi>>(), 56);
        assert_eq!(offset_of!(OptionalApiTable<CacheSharingApi>, table), 8);
    }

    /// Group 27's representation and table, by size, alignment and every field offset (ABI 25).
    #[test]
    fn tensor_exchange_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<TensorMemberRepr>(), 176);
        assert_eq!(align_of::<TensorMemberRepr>(), 8);
        assert_eq!(offset_of!(TensorMemberRepr, ranks), 8);
        assert_eq!(offset_of!(TensorMemberRepr, first_rank), 12);
        assert_eq!(offset_of!(TensorMemberRepr, link), 16);
        assert_eq!(offset_of!(TensorMemberRepr, reserved), 20);
        assert_eq!(offset_of!(TensorMemberRepr, join_timeout_ms), 24);
        assert_eq!(offset_of!(TensorMemberRepr, link_key), 32);
        assert_eq!(offset_of!(TensorMemberRepr, relay_path), 64);
        assert_eq!(offset_of!(TensorMemberRepr, reserved_tail), 172);
        assert_eq!(size_of::<TensorExchangeApi>(), 16);
        assert_eq!(offset_of!(TensorExchangeApi, join_tensor_group), 8);
        assert_eq!(size_of::<OptionalApiTable<TensorExchangeApi>>(), 24);
        assert_eq!(offset_of!(OptionalApiTable<TensorExchangeApi>, table), 8);
    }

    /// Group 26's representation and table, by size, alignment and every field offset (ABI 24).
    #[test]
    fn tensor_composition_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<TensorCompositionRepr>(), 56);
        assert_eq!(align_of::<TensorCompositionRepr>(), 8);
        assert_eq!(offset_of!(TensorCompositionRepr, ranks), 8);
        assert_eq!(offset_of!(TensorCompositionRepr, layout), 12);
        assert_eq!(offset_of!(TensorCompositionRepr, key_groups), 16);
        assert_eq!(offset_of!(TensorCompositionRepr, slices), 20);
        assert_eq!(offset_of!(TensorCompositionRepr, sum_rule), 24);
        assert_eq!(offset_of!(TensorCompositionRepr, canonical_depth), 28);
        assert_eq!(offset_of!(TensorCompositionRepr, step_exchange), 32);
        assert_eq!(offset_of!(TensorCompositionRepr, verify_exchange), 36);
        assert_eq!(offset_of!(TensorCompositionRepr, chunk_exchange), 40);
        assert_eq!(offset_of!(TensorCompositionRepr, exchange_encoding), 44);
        assert_eq!(offset_of!(TensorCompositionRepr, exchange_block), 48);
        assert_eq!(offset_of!(TensorCompositionRepr, reserved), 52);
        assert_eq!(size_of::<TensorCompositionApi>(), 16);
        assert_eq!(offset_of!(TensorCompositionApi, get_tensor_composition), 8);
        assert_eq!(size_of::<OptionalApiTable<TensorCompositionApi>>(), 24);
        assert_eq!(offset_of!(OptionalApiTable<TensorCompositionApi>, table), 8);
    }

    /// Group 25's representations and table, by size, alignment and every field offset (ABI 23).
    #[test]
    fn tensor_span_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<TensorRankRepr>(), 32);
        assert_eq!(align_of::<TensorRankRepr>(), 8);
        assert_eq!(offset_of!(TensorRankRepr, device), 8);
        assert_eq!(offset_of!(TensorRankRepr, pool_bytes), 24);
        assert_eq!(size_of::<TensorPlacementQueryRepr>(), 48);
        assert_eq!(offset_of!(TensorPlacementQueryRepr, ranks), 8);
        assert_eq!(offset_of!(TensorPlacementQueryRepr, key_encoding), 12);
        assert_eq!(offset_of!(TensorPlacementQueryRepr, value_encoding), 16);
        assert_eq!(offset_of!(TensorPlacementQueryRepr, reserved), 20);
        assert_eq!(offset_of!(TensorPlacementQueryRepr, seats), 24);
        assert_eq!(offset_of!(TensorPlacementQueryRepr, positions), 32);
        assert_eq!(offset_of!(TensorPlacementQueryRepr, chunk_tokens), 40);
        assert_eq!(size_of::<TensorPlacementRepr>(), 80);
        assert_eq!(offset_of!(TensorPlacementRepr, rank), 8);
        assert_eq!(offset_of!(TensorPlacementRepr, layout), 12);
        assert_eq!(offset_of!(TensorPlacementRepr, whole_reason), 16);
        assert_eq!(offset_of!(TensorPlacementRepr, cached_key_heads), 20);
        assert_eq!(offset_of!(TensorPlacementRepr, key_groups), 24);
        assert_eq!(offset_of!(TensorPlacementRepr, slices), 28);
        assert_eq!(offset_of!(TensorPlacementRepr, cache_bytes_per_block), 32);
        assert_eq!(offset_of!(TensorPlacementRepr, weight_bytes), 40);
        assert_eq!(offset_of!(TensorPlacementRepr, exchange_bytes), 48);
        assert_eq!(offset_of!(TensorPlacementRepr, working_allocations), 56);
        assert_eq!(offset_of!(TensorPlacementRepr, working_bytes), 64);
        assert_eq!(offset_of!(TensorPlacementRepr, working_budgeted), 72);
        assert_eq!(size_of::<TensorLinkRepr>(), 40);
        assert_eq!(offset_of!(TensorLinkRepr, rank_a), 8);
        assert_eq!(offset_of!(TensorLinkRepr, rank_b), 12);
        assert_eq!(offset_of!(TensorLinkRepr, road), 16);
        assert_eq!(offset_of!(TensorLinkRepr, measured), 20);
        assert_eq!(offset_of!(TensorLinkRepr, latency_ns), 24);
        assert_eq!(offset_of!(TensorLinkRepr, bytes_per_second), 32);
        assert_eq!(size_of::<TensorSpanApi>(), 32);
        assert_eq!(offset_of!(TensorSpanApi, span_tensor), 8);
        assert_eq!(offset_of!(TensorSpanApi, get_tensor_placement), 16);
        assert_eq!(offset_of!(TensorSpanApi, get_tensor_links), 24);
        assert_eq!(size_of::<OptionalApiTable<TensorSpanApi>>(), 40);
        assert_eq!(offset_of!(OptionalApiTable<TensorSpanApi>, table), 8);
    }

    /// Group 24's representations and table, by size, alignment and every field offset (ABI 22).
    #[test]
    fn compute_precision_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<PrecisionRoleRepr>(), 56);
        assert_eq!(align_of::<PrecisionRoleRepr>(), 8);
        assert_eq!(offset_of!(PrecisionRoleRepr, struct_size), 0);
        assert_eq!(offset_of!(PrecisionRoleRepr, role), 8);
        assert_eq!(offset_of!(PrecisionRoleRepr, requirement), 12);
        assert_eq!(offset_of!(PrecisionRoleRepr, encoding), 16);
        assert_eq!(offset_of!(PrecisionRoleRepr, reason), 20);
        assert_eq!(offset_of!(PrecisionRoleRepr, parameters), 24);
        assert_eq!(size_of::<PrecisionCapabilityRepr>(), 104);
        assert_eq!(offset_of!(PrecisionCapabilityRepr, role), 8);
        assert_eq!(offset_of!(PrecisionCapabilityRepr, flags), 12);
        assert_eq!(offset_of!(PrecisionCapabilityRepr, fixed_encodings), 16);
        assert_eq!(offset_of!(PrecisionCapabilityRepr, registry_encodings), 24);
        assert_eq!(offset_of!(PrecisionCapabilityRepr, parameter_min), 88);
        assert_eq!(offset_of!(PrecisionCapabilityRepr, parameter_max), 96);
        assert_eq!(size_of::<ComputePrecisionApi>(), 40);
        assert_eq!(
            offset_of!(ComputePrecisionApi, get_precision_capabilities),
            8
        );
        assert_eq!(offset_of!(ComputePrecisionApi, plan_working_set_bytes), 16);
        assert_eq!(offset_of!(ComputePrecisionApi, set_precision_plan), 24);
        assert_eq!(offset_of!(ComputePrecisionApi, get_precision_plan), 32);
        assert_eq!(size_of::<OptionalApiTable<ComputePrecisionApi>>(), 48);
        assert_eq!(offset_of!(OptionalApiTable<ComputePrecisionApi>, table), 8);
    }

    /// Group 23's representation and table, by size, alignment and every field offset (ABI 21).
    #[test]
    fn device_span_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<DeviceStageRepr>(), 32);
        assert_eq!(align_of::<DeviceStageRepr>(), 8);
        assert_eq!(offset_of!(DeviceStageRepr, struct_size), 0);
        assert_eq!(offset_of!(DeviceStageRepr, device), 8);
        assert_eq!(offset_of!(DeviceStageRepr, layer_end), 24);
        assert_eq!(offset_of!(DeviceStageRepr, reserved), 28);
        // ABI 56 appends `plan_stage_working_set`: 24 -> 32 bytes, the wrapper 32 -> 40.
        assert_eq!(size_of::<DeviceSpanApi>(), 32);
        assert_eq!(offset_of!(DeviceSpanApi, span_model), 8);
        assert_eq!(offset_of!(DeviceSpanApi, get_stage_ledger), 16);
        assert_eq!(offset_of!(DeviceSpanApi, plan_stage_working_set), 24);
        assert_eq!(size_of::<OptionalApiTable<DeviceSpanApi>>(), 40);
        assert_eq!(offset_of!(OptionalApiTable<DeviceSpanApi>, table), 8);
    }

    /// Group 22's representation and table, by size, alignment and every field offset (ABI 20).
    #[test]
    fn speculative_verify_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<VerifyRunRepr>(), 40);
        assert_eq!(align_of::<VerifyRunRepr>(), 8);
        assert_eq!(offset_of!(VerifyRunRepr, slot), 8);
        assert_eq!(offset_of!(VerifyRunRepr, reserved), 12);
        assert_eq!(offset_of!(VerifyRunRepr, first_position), 16);
        assert_eq!(offset_of!(VerifyRunRepr, tokens), 24);
        assert_eq!(size_of::<CommitVerifiedRepr>(), 24);
        assert_eq!(align_of::<CommitVerifiedRepr>(), 8);
        assert_eq!(offset_of!(CommitVerifiedRepr, slot), 8);
        assert_eq!(offset_of!(CommitVerifiedRepr, reserved), 12);
        assert_eq!(offset_of!(CommitVerifiedRepr, kept), 16);
        // ABI 84 appends `verify_call_rows`; the table and its wrapper grow by its 8 bytes
        // ABI 86 appends `let_go_drafting`; the table and its wrapper grow by 8 bytes again
        // ABI 92 appends `hold_drafting`; 8 bytes more
        assert_eq!(size_of::<SpeculativeVerifyApi>(), 64);
        assert_eq!(offset_of!(SpeculativeVerifyApi, verify_rows), 8);
        assert_eq!(offset_of!(SpeculativeVerifyApi, commit_verified), 16);
        assert_eq!(offset_of!(SpeculativeVerifyApi, attach_drafter), 24);
        assert_eq!(offset_of!(SpeculativeVerifyApi, draft), 32);
        assert_eq!(offset_of!(SpeculativeVerifyApi, verify_call_rows), 40);
        assert_eq!(offset_of!(SpeculativeVerifyApi, let_go_drafting), 48);
        assert_eq!(offset_of!(SpeculativeVerifyApi, hold_drafting), 56);
        assert_eq!(size_of::<OptionalApiTable<SpeculativeVerifyApi>>(), 72);
        assert_eq!(offset_of!(OptionalApiTable<SpeculativeVerifyApi>, table), 8);
    }

    /// Group 21's representations and table, by size, alignment and every field offset the ADR
    /// states (ADR-0045). Written by value, as every row here is.
    #[test]
    fn tensor_graph_representations_are_laid_out_as_the_contract_states() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<GraphLoadRepr>(), 472);
        assert_eq!(align_of::<GraphLoadRepr>(), 8);
        assert_eq!(offset_of!(GraphLoadRepr, source_artifact_hash), 8);
        assert_eq!(offset_of!(GraphLoadRepr, source_artifact_length), 80);
        assert_eq!(offset_of!(GraphLoadRepr, profile), 88);
        assert_eq!(offset_of!(GraphLoadRepr, signature_hash), 272);
        assert_eq!(offset_of!(GraphLoadRepr, snapshot_hash), 344);
        assert_eq!(offset_of!(GraphLoadRepr, seats), 416);
        assert_eq!(offset_of!(GraphLoadRepr, max_requests), 420);
        assert_eq!(offset_of!(GraphLoadRepr, weights_on_card_kind), 424);
        assert_eq!(offset_of!(GraphLoadRepr, reserved), 428);
        assert_eq!(offset_of!(GraphLoadRepr, weights_on_card_value), 432);
        assert_eq!(offset_of!(GraphLoadRepr, inputs), 440);
        assert_eq!(offset_of!(GraphLoadRepr, outputs), 456);

        assert_eq!(size_of::<GraphLoadAnswerRepr>(), 56);
        assert_eq!(offset_of!(GraphLoadAnswerRepr, load), 8);
        assert_eq!(offset_of!(GraphLoadAnswerRepr, workspace), 24);
        assert_eq!(offset_of!(GraphLoadAnswerRepr, arena_bytes_per_seat), 40);
        assert_eq!(offset_of!(GraphLoadAnswerRepr, reserved), 48);

        assert_eq!(size_of::<GraphPortRepr>(), 192);
        assert_eq!(offset_of!(GraphPortRepr, role), 8);
        assert_eq!(offset_of!(GraphPortRepr, pair), 12);
        assert_eq!(offset_of!(GraphPortRepr, dtype), 16);
        assert_eq!(offset_of!(GraphPortRepr, rank), 20);
        assert_eq!(offset_of!(GraphPortRepr, min), 24);
        assert_eq!(offset_of!(GraphPortRepr, max), 88);
        assert_eq!(offset_of!(GraphPortRepr, symbol), 152);
        assert_eq!(offset_of!(GraphPortRepr, value_dependent), 184);
        assert_eq!(offset_of!(GraphPortRepr, reserved), 188);

        assert_eq!(size_of::<GraphRequestRepr>(), 40);
        assert_eq!(offset_of!(GraphRequestRepr, inputs), 8);
        assert_eq!(offset_of!(GraphRequestRepr, outputs), 24);

        assert_eq!(size_of::<GraphTensorRepr>(), 104);
        assert_eq!(offset_of!(GraphTensorRepr, port), 8);
        assert_eq!(offset_of!(GraphTensorRepr, dtype), 12);
        assert_eq!(offset_of!(GraphTensorRepr, rank), 16);
        assert_eq!(offset_of!(GraphTensorRepr, reserved), 20);
        assert_eq!(offset_of!(GraphTensorRepr, shape), 24);
        assert_eq!(offset_of!(GraphTensorRepr, bytes), 88);

        assert_eq!(size_of::<GraphOutputRepr>(), 112);
        assert_eq!(offset_of!(GraphOutputRepr, port), 8);
        assert_eq!(offset_of!(GraphOutputRepr, dtype), 12);
        assert_eq!(offset_of!(GraphOutputRepr, rank), 16);
        assert_eq!(offset_of!(GraphOutputRepr, reserved), 20);
        assert_eq!(offset_of!(GraphOutputRepr, shape), 24);
        assert_eq!(offset_of!(GraphOutputRepr, bytes), 88);
        assert_eq!(offset_of!(GraphOutputRepr, written), 104);

        assert_eq!(size_of::<TensorGraphApi>(), 24);
        assert_eq!(offset_of!(TensorGraphApi, begin_graph_load), 8);
        assert_eq!(offset_of!(TensorGraphApi, run_graph), 16);
        assert_eq!(size_of::<OptionalApiTable<TensorGraphApi>>(), 32);
        assert_eq!(offset_of!(OptionalApiTable<TensorGraphApi>, table), 8);
    }

    /// Group 20's input and table, by size, alignment and field offset (ADR-0043).
    #[test]
    fn model_encode_representations_are_laid_out_as_the_contract_states() {
        assert_eq!(std::mem::size_of::<EncodeInputRepr>(), 48);
        assert_eq!(std::mem::align_of::<EncodeInputRepr>(), 8);
        assert_eq!(std::mem::offset_of!(EncodeInputRepr, tokens), 8);
        assert_eq!(std::mem::offset_of!(EncodeInputRepr, output), 24);
        assert_eq!(std::mem::offset_of!(EncodeInputRepr, reserved), 28);
        assert_eq!(std::mem::offset_of!(EncodeInputRepr, select), 32);
        assert_eq!(std::mem::size_of::<ModelEncodeApi>(), 16);
        assert_eq!(std::mem::align_of::<ModelEncodeApi>(), 8);
        assert_eq!(std::mem::offset_of!(ModelEncodeApi, encode), 8);
        assert_eq!(std::mem::size_of::<OptionalApiTable<ModelEncodeApi>>(), 24);
        assert_eq!(
            std::mem::offset_of!(OptionalApiTable<ModelEncodeApi>, table),
            8
        );
    }

    /// The six ADR-0034 Stage 2 representations, by size, alignment and field offset.
    ///
    /// Written by value rather than derived from `size_of`, for the reason the rest of this module
    /// is: a layout assertion that measures what it is asserting cannot fail.
    #[test]
    fn model_execution_state_representations_are_laid_out_as_the_contract_states() {
        assert_eq!(std::mem::size_of::<SeatContextRepr>(), 72);
        assert_eq!(std::mem::align_of::<SeatContextRepr>(), 8);
        assert_eq!(std::mem::offset_of!(SeatContextRepr, security), 8);
        assert_eq!(
            std::mem::offset_of!(SeatContextRepr, device_incarnation),
            24
        );
        assert_eq!(std::mem::offset_of!(SeatContextRepr, model), 32);
        assert_eq!(std::mem::offset_of!(SeatContextRepr, workspace), 48);
        assert_eq!(std::mem::offset_of!(SeatContextRepr, slot), 64);
        assert_eq!(std::mem::offset_of!(SeatContextRepr, waiting), 68);

        assert_eq!(std::mem::size_of::<SeatReservationRepr>(), 32);
        assert_eq!(std::mem::align_of::<SeatReservationRepr>(), 8);
        assert_eq!(std::mem::offset_of!(SeatReservationRepr, granted), 8);
        assert_eq!(std::mem::offset_of!(SeatReservationRepr, prompt_word), 12);
        assert_eq!(std::mem::offset_of!(SeatReservationRepr, blocks_wanted), 16);
        assert_eq!(
            std::mem::offset_of!(SeatReservationRepr, blocks_available),
            24
        );

        assert_eq!(std::mem::size_of::<SeatCapacityRepr>(), 64);
        assert_eq!(std::mem::align_of::<SeatCapacityRepr>(), 8);
        assert_eq!(std::mem::offset_of!(SeatCapacityRepr, held_blocks), 8);
        assert_eq!(std::mem::offset_of!(SeatCapacityRepr, pool_blocks), 16);
        assert_eq!(
            std::mem::offset_of!(SeatCapacityRepr, minimum_prefill_chunk),
            24
        );
        assert_eq!(
            std::mem::offset_of!(SeatCapacityRepr, prefix_bytes_per_block),
            32
        );
        assert_eq!(
            std::mem::offset_of!(SeatCapacityRepr, prefix_block_positions),
            40
        );
        assert_eq!(
            std::mem::offset_of!(SeatCapacityRepr, parked_prefix_capacity),
            48
        );
        assert_eq!(
            std::mem::offset_of!(SeatCapacityRepr, widest_parked_prefix_bytes),
            56
        );

        // ABI 61 appends the host key/value store's blocks and free blocks (88 -> 104 bytes), ABI 62 the card blocks
        // leaving in spill jobs (104 -> 112).
        assert_eq!(std::mem::size_of::<PlacementReportRepr>(), 112);
        assert_eq!(std::mem::align_of::<PlacementReportRepr>(), 8);
        assert_eq!(std::mem::offset_of!(PlacementReportRepr, blocks), 8);
        assert_eq!(std::mem::offset_of!(PlacementReportRepr, free), 16);
        assert_eq!(std::mem::offset_of!(PlacementReportRepr, cache_bytes), 24);
        assert_eq!(std::mem::offset_of!(PlacementReportRepr, asked_kind), 32);
        assert_eq!(
            std::mem::offset_of!(PlacementReportRepr, asked_reserved),
            36
        );
        assert_eq!(std::mem::offset_of!(PlacementReportRepr, asked_value), 40);
        assert_eq!(
            std::mem::offset_of!(PlacementReportRepr, fitted_present),
            48
        );
        assert_eq!(
            std::mem::offset_of!(PlacementReportRepr, card_free_present),
            52
        );
        assert_eq!(std::mem::offset_of!(PlacementReportRepr, kfd_available), 56);
        assert_eq!(std::mem::offset_of!(PlacementReportRepr, card_free), 64);
        assert_eq!(
            std::mem::offset_of!(PlacementReportRepr, fitted_to_present),
            72
        );
        assert_eq!(std::mem::offset_of!(PlacementReportRepr, reserved), 76);
        assert_eq!(std::mem::offset_of!(PlacementReportRepr, fitted_to), 80);
        assert_eq!(std::mem::offset_of!(PlacementReportRepr, store_blocks), 88);
        assert_eq!(std::mem::offset_of!(PlacementReportRepr, store_free), 96);
        assert_eq!(std::mem::offset_of!(PlacementReportRepr, leaving), 104);

        assert_eq!(std::mem::size_of::<PrefixContextRepr>(), 104);
        assert_eq!(std::mem::align_of::<PrefixContextRepr>(), 8);
        assert_eq!(std::mem::offset_of!(PrefixContextRepr, security), 8);
        assert_eq!(
            std::mem::offset_of!(PrefixContextRepr, device_incarnation),
            24
        );
        assert_eq!(std::mem::offset_of!(PrefixContextRepr, model), 32);
        assert_eq!(std::mem::offset_of!(PrefixContextRepr, workspace), 48);
        assert_eq!(std::mem::offset_of!(PrefixContextRepr, slot), 64);
        assert_eq!(std::mem::offset_of!(PrefixContextRepr, reserved), 68);
        assert_eq!(std::mem::offset_of!(PrefixContextRepr, handle), 72);
        assert_eq!(std::mem::offset_of!(PrefixContextRepr, positions), 80);
        assert_eq!(std::mem::offset_of!(PrefixContextRepr, was_at), 88);
        assert_eq!(std::mem::offset_of!(PrefixContextRepr, at), 96);

        assert_eq!(std::mem::size_of::<BatchedStepRepr>(), 24);
        assert_eq!(std::mem::align_of::<BatchedStepRepr>(), 8);
        assert_eq!(std::mem::offset_of!(BatchedStepRepr, slot), 8);
        assert_eq!(std::mem::offset_of!(BatchedStepRepr, token), 12);
        assert_eq!(std::mem::offset_of!(BatchedStepRepr, position), 16);

        assert_eq!(std::mem::size_of::<ModelExecutionStateApi>(), 112);
        assert_eq!(std::mem::align_of::<ModelExecutionStateApi>(), 8);
        assert_eq!(
            std::mem::size_of::<OptionalApiTable<ModelExecutionStateApi>>(),
            120
        );
        assert_eq!(
            std::mem::align_of::<OptionalApiTable<ModelExecutionStateApi>>(),
            8
        );
    }

    /// The ADR-0037 ledger and the group-16 table, by size, alignment and field offset — by value,
    /// for the reason the test above gives.
    #[test]
    fn serving_support_representations_are_laid_out_as_the_contract_states() {
        assert_eq!(std::mem::size_of::<PlacementLedgerRepr>(), 264);
        assert_eq!(std::mem::align_of::<PlacementLedgerRepr>(), 8);
        for (field, offset) in [
            (
                "card_before",
                std::mem::offset_of!(PlacementLedgerRepr, card_before),
            ),
            (
                "card_now",
                std::mem::offset_of!(PlacementLedgerRepr, card_now),
            ),
            (
                "weights",
                std::mem::offset_of!(PlacementLedgerRepr, weights),
            ),
            (
                "weights_on_card",
                std::mem::offset_of!(PlacementLedgerRepr, weights_on_card),
            ),
            (
                "weights_in_host",
                std::mem::offset_of!(PlacementLedgerRepr, weights_in_host),
            ),
            ("cache", std::mem::offset_of!(PlacementLedgerRepr, cache)),
            (
                "cache_on_card",
                std::mem::offset_of!(PlacementLedgerRepr, cache_on_card),
            ),
            (
                "cache_in_host",
                std::mem::offset_of!(PlacementLedgerRepr, cache_in_host),
            ),
            (
                "working",
                std::mem::offset_of!(PlacementLedgerRepr, working),
            ),
            ("host", std::mem::offset_of!(PlacementLedgerRepr, host)),
            (
                "on_card_total",
                std::mem::offset_of!(PlacementLedgerRepr, on_card_total),
            ),
            (
                "card_says",
                std::mem::offset_of!(PlacementLedgerRepr, card_says),
            ),
            (
                "unaccounted",
                std::mem::offset_of!(PlacementLedgerRepr, unaccounted),
            ),
            (
                "consistent",
                std::mem::offset_of!(PlacementLedgerRepr, consistent),
            ),
            (
                "reserved",
                std::mem::offset_of!(PlacementLedgerRepr, reserved),
            ),
            (
                "live_card",
                std::mem::offset_of!(PlacementLedgerRepr, live_card),
            ),
            (
                "frozen_queues",
                std::mem::offset_of!(PlacementLedgerRepr, frozen_queues),
            ),
            (
                "queue_quarantine_kind",
                std::mem::offset_of!(PlacementLedgerRepr, queue_quarantine_kind),
            ),
            (
                "queue_quarantine_errno",
                std::mem::offset_of!(PlacementLedgerRepr, queue_quarantine_errno),
            ),
            (
                "freeze_kind",
                std::mem::offset_of!(PlacementLedgerRepr, freeze_kind),
            ),
            (
                "freeze_errno",
                std::mem::offset_of!(PlacementLedgerRepr, freeze_errno),
            ),
            (
                "freeze_phase",
                std::mem::offset_of!(PlacementLedgerRepr, freeze_phase),
            ),
            (
                "freeze_reserved",
                std::mem::offset_of!(PlacementLedgerRepr, freeze_reserved),
            ),
        ] {
            let expected = match field {
                "card_before" => 8,
                "card_now" => 16,
                "weights" => 24,
                "weights_on_card" => 32,
                "weights_in_host" => 40,
                "cache" => 48,
                "cache_on_card" => 56,
                "cache_in_host" => 64,
                "working" => 72,
                "host" => 80,
                "on_card_total" => 88,
                "card_says" => 96,
                "unaccounted" => 104,
                "consistent" => 112,
                "reserved" => 116,
                "live_card" => 120,
                "frozen_queues" => 232,
                "queue_quarantine_kind" => 240,
                "queue_quarantine_errno" => 244,
                "freeze_kind" => 248,
                "freeze_errno" => 252,
                "freeze_phase" => 256,
                "freeze_reserved" => 260,
                _ => usize::MAX,
            };
            assert_eq!(offset, expected, "{field}");
        }

        assert_eq!(std::mem::size_of::<ServingSupportApi>(), 32);
        assert_eq!(std::mem::align_of::<ServingSupportApi>(), 8);
        assert_eq!(
            std::mem::offset_of!(ServingSupportApi, set_prefix_store_budget),
            8
        );
        assert_eq!(
            std::mem::offset_of!(ServingSupportApi, get_placement_ledger),
            16
        );
        assert_eq!(
            std::mem::offset_of!(ServingSupportApi, last_step_occupancy),
            24
        );
        assert_eq!(
            std::mem::size_of::<OptionalApiTable<ServingSupportApi>>(),
            40
        );
        assert_eq!(
            std::mem::align_of::<OptionalApiTable<ServingSupportApi>>(),
            8
        );

        assert_eq!(std::mem::size_of::<ModelStepRowsApi>(), 16);
        assert_eq!(std::mem::align_of::<ModelStepRowsApi>(), 8);
        assert_eq!(std::mem::offset_of!(ModelStepRowsApi, step_rows), 8);
        assert_eq!(
            std::mem::size_of::<OptionalApiTable<ModelStepRowsApi>>(),
            24
        );
        assert_eq!(
            std::mem::align_of::<OptionalApiTable<ModelStepRowsApi>>(),
            8
        );

        // ABI 14 (ADR-0039): the three placement representations and the group's table.
        assert_eq!(std::mem::size_of::<PlacementCapabilitiesRepr>(), 88);
        assert_eq!(std::mem::align_of::<PlacementCapabilitiesRepr>(), 8);
        for (offset, expected) in [
            (
                std::mem::offset_of!(PlacementCapabilitiesRepr, struct_size),
                0,
            ),
            (
                std::mem::offset_of!(PlacementCapabilitiesRepr, tier_count),
                8,
            ),
            (
                std::mem::offset_of!(PlacementCapabilitiesRepr, reserved),
                12,
            ),
            (
                std::mem::offset_of!(PlacementCapabilitiesRepr, device_free),
                16,
            ),
            (
                std::mem::offset_of!(PlacementCapabilitiesRepr, device_total),
                24,
            ),
            (
                std::mem::offset_of!(PlacementCapabilitiesRepr, host_free),
                32,
            ),
            (
                std::mem::offset_of!(PlacementCapabilitiesRepr, host_total),
                40,
            ),
            (
                std::mem::offset_of!(PlacementCapabilitiesRepr, allocation_granule),
                48,
            ),
            (
                std::mem::offset_of!(PlacementCapabilitiesRepr, alignment),
                56,
            ),
            (
                std::mem::offset_of!(PlacementCapabilitiesRepr, driver_headroom),
                64,
            ),
            (
                std::mem::offset_of!(PlacementCapabilitiesRepr, block_positions),
                72,
            ),
            // ABI 19: the prompt pass, appended.
            (
                std::mem::offset_of!(PlacementCapabilitiesRepr, prefill_chunk_positions),
                80,
            ),
        ] {
            assert_eq!(offset, expected);
        }
        // ABI 19's cache-encoding row: three words.
        assert_eq!(std::mem::size_of::<CacheEncodingRowRepr>(), 24);
        assert_eq!(std::mem::align_of::<CacheEncodingRowRepr>(), 8);
        assert_eq!(std::mem::offset_of!(CacheEncodingRowRepr, pairs), 8);
        assert_eq!(std::mem::offset_of!(CacheEncodingRowRepr, reserved), 16);
        // ABI 74 appends a pool's reach: 64 -> 72 bytes.
        assert_eq!(std::mem::size_of::<KvBlockBytesRepr>(), 72);
        assert_eq!(std::mem::align_of::<KvBlockBytesRepr>(), 8);
        for (offset, expected) in [
            (std::mem::offset_of!(KvBlockBytesRepr, key_encoding), 8),
            (std::mem::offset_of!(KvBlockBytesRepr, value_encoding), 12),
            (std::mem::offset_of!(KvBlockBytesRepr, block_positions), 16),
            (std::mem::offset_of!(KvBlockBytesRepr, cache_layers), 24),
            (
                std::mem::offset_of!(KvBlockBytesRepr, key_bytes_per_block),
                32,
            ),
            (
                std::mem::offset_of!(KvBlockBytesRepr, value_bytes_per_block),
                40,
            ),
            (std::mem::offset_of!(KvBlockBytesRepr, key_slack_bytes), 48),
            (
                std::mem::offset_of!(KvBlockBytesRepr, value_slack_bytes),
                56,
            ),
            (std::mem::offset_of!(KvBlockBytesRepr, most_pool_bytes), 64),
        ] {
            assert_eq!(offset, expected);
        }
        // ABI 57 appends the device's weights: 88 -> 96 bytes.
        assert_eq!(std::mem::size_of::<WorkingSetRepr>(), 96);
        assert_eq!(std::mem::align_of::<WorkingSetRepr>(), 8);
        assert_eq!(std::mem::offset_of!(WorkingSetRepr, allocations), 8);
        assert_eq!(std::mem::offset_of!(WorkingSetRepr, bytes), 16);
        assert_eq!(std::mem::offset_of!(WorkingSetRepr, budgeted), 24);
        // ABI 33 appends the host-resident weight statement.
        assert_eq!(
            std::mem::offset_of!(WorkingSetRepr, host_resident_weight_bytes),
            32
        );
        // ABI 50 appends the host-held statement.
        assert_eq!(std::mem::offset_of!(WorkingSetRepr, host_held_bytes), 40);
        assert_eq!(std::mem::offset_of!(WorkingSetRepr, pass_scratch_bytes), 48);
        assert_eq!(std::mem::offset_of!(WorkingSetRepr, graph_bytes), 56);
        assert_eq!(std::mem::offset_of!(WorkingSetRepr, code_bytes), 64);
        assert_eq!(std::mem::offset_of!(WorkingSetRepr, exchange_bytes), 72);
        assert_eq!(
            std::mem::offset_of!(WorkingSetRepr, weights_prepared_bytes),
            80
        );
        assert_eq!(
            std::mem::offset_of!(WorkingSetRepr, device_weight_bytes),
            88
        );
        assert_eq!(std::mem::size_of::<PlacementCapabilitiesApi>(), 40);
        assert_eq!(std::mem::align_of::<PlacementCapabilitiesApi>(), 8);
        assert_eq!(
            std::mem::offset_of!(PlacementCapabilitiesApi, get_placement_capabilities),
            8
        );
        assert_eq!(
            std::mem::offset_of!(PlacementCapabilitiesApi, get_kv_block_bytes),
            16
        );
        assert_eq!(
            std::mem::offset_of!(PlacementCapabilitiesApi, working_set_bytes),
            24
        );
        // ABI 19: appended last.
        assert_eq!(
            std::mem::offset_of!(PlacementCapabilitiesApi, get_cache_encodings),
            32
        );
        assert_eq!(
            std::mem::size_of::<OptionalApiTable<PlacementCapabilitiesApi>>(),
            48
        );
        assert_eq!(
            std::mem::align_of::<OptionalApiTable<PlacementCapabilitiesApi>>(),
            8
        );

        // ABI 15 (ADR-0040): the two weight-streaming representations and the group's table.
        assert_eq!(std::mem::size_of::<StreamingWindowRepr>(), 48);
        assert_eq!(std::mem::align_of::<StreamingWindowRepr>(), 8);
        for (offset, expected) in [
            (std::mem::offset_of!(StreamingWindowRepr, struct_size), 0),
            (std::mem::offset_of!(StreamingWindowRepr, slots), 8),
            (std::mem::offset_of!(StreamingWindowRepr, unit_bytes), 16),
            (std::mem::offset_of!(StreamingWindowRepr, window_bytes), 24),
            (std::mem::offset_of!(StreamingWindowRepr, units), 32),
            (
                std::mem::offset_of!(StreamingWindowRepr, resident_bytes),
                40,
            ),
        ] {
            assert_eq!(offset, expected);
        }
        assert_eq!(std::mem::size_of::<WeightTiersRepr>(), 1056);
        assert_eq!(std::mem::align_of::<WeightTiersRepr>(), 8);
        for (offset, expected) in [
            (std::mem::offset_of!(WeightTiersRepr, struct_size), 0),
            (std::mem::offset_of!(WeightTiersRepr, host_bytes), 8),
            (std::mem::offset_of!(WeightTiersRepr, disk_bytes), 16),
            (std::mem::offset_of!(WeightTiersRepr, spill_dir_len), 24),
            (std::mem::offset_of!(WeightTiersRepr, reserved), 28),
            (std::mem::offset_of!(WeightTiersRepr, spill_dir), 32),
        ] {
            assert_eq!(offset, expected);
        }
        assert_eq!(std::mem::size_of::<WeightStreamingApi>(), 56);
        assert_eq!(std::mem::align_of::<WeightStreamingApi>(), 8);
        assert_eq!(
            std::mem::offset_of!(WeightStreamingApi, streaming_window_bytes),
            8
        );
        assert_eq!(
            std::mem::offset_of!(WeightStreamingApi, set_weight_tiers),
            16
        );
        assert_eq!(
            std::mem::offset_of!(WeightStreamingApi, get_weights_on_disk),
            24
        );
        // ABI 47 appends the three unit-tier words (ADR-0068 section 13.2).
        assert_eq!(
            std::mem::offset_of!(WeightStreamingApi, plan_unit_tiers),
            32
        );
        assert_eq!(std::mem::offset_of!(WeightStreamingApi, set_unit_homes), 40);
        assert_eq!(std::mem::offset_of!(WeightStreamingApi, get_unit_tiers), 48);
        assert_eq!(
            std::mem::size_of::<OptionalApiTable<WeightStreamingApi>>(),
            64
        );
        // The seat's disk share (ADR-0040 §4): a size and one figure.
        assert_eq!(std::mem::size_of::<WeightsOnDiskRepr>(), 16);
        assert_eq!(std::mem::align_of::<WeightsOnDiskRepr>(), 8);
        assert_eq!(std::mem::offset_of!(WeightsOnDiskRepr, weights_on_disk), 8);
        assert_eq!(
            std::mem::align_of::<OptionalApiTable<WeightStreamingApi>>(),
            8
        );
    }

    /// The three unit-tier representations of ABI 47 (ADR-0068 section 13.2), by size, alignment
    /// and every field offset, and the stream block of the shape.
    #[test]
    fn the_unit_tier_representations_and_the_stream_block_are_pinned() {
        use crate::plugin::repr::StreamShapeRepr;
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<UnitClassRepr>(), 16);
        assert_eq!(offset_of!(UnitClassRepr, unit_bytes), 0);
        assert_eq!(offset_of!(UnitClassRepr, units), 8);
        assert_eq!(size_of::<UnitTierPlanRepr>(), 72);
        assert_eq!(align_of::<UnitTierPlanRepr>(), 8);
        assert_eq!(offset_of!(UnitTierPlanRepr, struct_size), 0);
        assert_eq!(offset_of!(UnitTierPlanRepr, classes), 8);
        assert_eq!(offset_of!(UnitTierPlanRepr, fixed_bytes), 56);
        assert_eq!(offset_of!(UnitTierPlanRepr, profile_counts), 64);
        assert_eq!(size_of::<UnitHomeCountsRepr>(), 24);
        assert_eq!(offset_of!(UnitHomeCountsRepr, card), 0);
        assert_eq!(offset_of!(UnitHomeCountsRepr, host), 8);
        assert_eq!(offset_of!(UnitHomeCountsRepr, disk), 16);
        assert_eq!(size_of::<UnitHomesRepr>(), 176);
        assert_eq!(align_of::<UnitHomesRepr>(), 8);
        assert_eq!(offset_of!(UnitHomesRepr, classes), 8);
        assert_eq!(offset_of!(UnitHomesRepr, card_pool_slots), 80);
        assert_eq!(offset_of!(UnitHomesRepr, host_cache_slots), 88);
        assert_eq!(offset_of!(UnitHomesRepr, profile_present), 96);
        assert_eq!(offset_of!(UnitHomesRepr, reserved), 100);
        assert_eq!(offset_of!(UnitHomesRepr, profile), 104);
        assert_eq!(size_of::<UnitTierBytesRepr>(), 24);
        assert_eq!(offset_of!(UnitTierBytesRepr, card_bytes), 0);
        assert_eq!(offset_of!(UnitTierBytesRepr, host_bytes), 8);
        assert_eq!(offset_of!(UnitTierBytesRepr, disk_bytes), 16);
        assert_eq!(size_of::<UnitTierLedgerRepr>(), 136);
        assert_eq!(align_of::<UnitTierLedgerRepr>(), 8);
        assert_eq!(offset_of!(UnitTierLedgerRepr, classes), 8);
        assert_eq!(offset_of!(UnitTierLedgerRepr, card_pool_bytes), 80);
        assert_eq!(offset_of!(UnitTierLedgerRepr, host_cache_bytes), 88);
        assert_eq!(offset_of!(UnitTierLedgerRepr, hits), 96);
        assert_eq!(offset_of!(UnitTierLedgerRepr, cpu_computed), 104);
        assert_eq!(offset_of!(UnitTierLedgerRepr, link_read), 112);
        assert_eq!(offset_of!(UnitTierLedgerRepr, copied), 120);
        assert_eq!(offset_of!(UnitTierLedgerRepr, disk_reads), 128);
        // The stream block: sixteen words after the routed block's eight.
        assert_eq!(size_of::<StreamShapeRepr>(), 128);
        assert_eq!(offset_of!(ModelShapeRepr, moe), 144);
        assert_eq!(offset_of!(ModelShapeRepr, stream), 208);
        for (offset, expected) in [
            (offset_of!(StreamShapeRepr, stream_present), 0),
            (offset_of!(StreamShapeRepr, branches), 8),
            (offset_of!(StreamShapeRepr, branch_rank), 16),
            (offset_of!(StreamShapeRepr, index_heads), 24),
            (offset_of!(StreamShapeRepr, index_kv_heads), 32),
            (offset_of!(StreamShapeRepr, index_head_dim), 40),
            (offset_of!(StreamShapeRepr, index_budget), 48),
            (offset_of!(StreamShapeRepr, index_block), 56),
            (offset_of!(StreamShapeRepr, table_layer), 64),
            (offset_of!(StreamShapeRepr, table_rows), 72),
            (offset_of!(StreamShapeRepr, table_width), 80),
            (offset_of!(StreamShapeRepr, table_heads), 88),
            (offset_of!(StreamShapeRepr, table_conv_kernel), 96),
            (offset_of!(StreamShapeRepr, table_conv_dilation), 104),
            (offset_of!(StreamShapeRepr, draft_layers), 112),
            (offset_of!(StreamShapeRepr, reserved), 120),
        ] {
            assert_eq!(offset, expected);
        }
        assert_eq!(
            offset_of!(crate::plugin::repr::MoeShapeRepr, shared_gate),
            56
        );
    }

    #[test]
    fn output_witnesses_are_zero_sized_until_callback_writes_them() {
        let pair = ModelLoadWorkspacePairRepr {
            struct_size: 0,
            load: ModelLoadHandle::NULL,
            workspace: WorkspaceHandle::NULL,
        };
        assert!(pair.admit().is_err());

        let capacity = WorkspaceCapacityRepr {
            struct_size: 0,
            served_window: 0,
            seats: 0,
            seats_reserved: 0,
            admission_padding: 0,
            pool_blocks: 0,
        };
        assert!(capacity.admit().is_err());
    }

    #[test]
    fn workspace_policy_checks_wide_products_closed_values_and_reserved_fields() {
        let mut policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_POSITIONS,
            pool_reserved: 0,
            pool_value: 1,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_AT_MOST,
            weights_on_card_value: 1,
            kv_in_host: 0,
            seats: 2,
            seats_reserved: 0,
            selected_context: u64::from(u32::MAX) + 1,
            prefill_chunk_tokens: 1,
        };
        assert!(policy.admit().is_ok());

        policy.selected_context = u64::MAX;
        policy.seats = 1;
        policy.prefill_chunk_tokens = u64::MAX;
        assert!(policy.admit().is_ok());
        policy.seats = 2;
        assert!(policy.admit().is_err());

        policy.selected_context = 1;
        policy.prefill_chunk_tokens = 1;
        policy.pool_kind = WorkspacePolicyRepr::POOL_WHOLE;
        policy.pool_value = 1;
        assert!(policy.admit().is_err());
        policy.pool_kind = WorkspacePolicyRepr::POOL_FIT_DEVICE;
        assert!(policy.admit().is_err());
        policy.pool_kind = WorkspacePolicyRepr::POOL_POSITIONS;
        policy.pool_value = 0;
        assert!(policy.admit().is_err());
        policy.pool_kind = WorkspacePolicyRepr::POOL_FIT_BUDGET;
        assert!(policy.admit().is_err());

        policy.pool_kind = WorkspacePolicyRepr::POOL_POSITIONS;
        policy.pool_value = 1;
        policy.weights_on_card_kind = WorkspacePolicyRepr::WEIGHTS_FIT;
        policy.weights_on_card_value = 1;
        assert!(policy.admit().is_err());
        policy.weights_on_card_kind = WorkspacePolicyRepr::WEIGHTS_WHOLE;
        assert!(policy.admit().is_err());
        policy.weights_on_card_kind = WorkspacePolicyRepr::WEIGHTS_AT_MOST;
        policy.weights_on_card_value = 0;
        assert!(policy.admit().is_err());

        policy.weights_on_card_value = 1;
        policy.pool_reserved = 1;
        assert!(policy.admit().is_err());
        policy.pool_reserved = 0;
        policy.seats_reserved = 1;
        assert!(policy.admit().is_err());
    }

    #[test]
    fn model_shape_matches_the_admitted_dense_and_recurrent_predicates() {
        assert!(dense_shape().admit().is_ok());
        assert!(recurrent_shape().admit().is_ok());

        let mut changed = dense_shape();
        changed.kv_elements += 1;
        assert!(changed.admit().is_err());
        changed = dense_shape();
        changed.query_heads = 7;
        assert!(changed.admit().is_err());
        changed = dense_shape();
        changed.rotary_dim = 7;
        assert!(changed.admit().is_err());
        changed = dense_shape();
        changed.rotary_dim = changed.head_dim + 2;
        assert!(changed.admit().is_err());
        // No rotary embedding (the speech profile's shape) is a shape, and states no base.
        changed = dense_shape();
        changed.rotary_dim = 0;
        assert!(changed.admit().is_err(), "a base with no rotation");
        changed.rope_base_bits = 0;
        assert!(changed.admit().is_ok());
        changed = dense_shape();
        changed.rope_base_bits = f32::NAN.to_bits();
        assert!(changed.admit().is_err());
        changed = dense_shape();
        changed.epsilon_bits = 0.0_f32.to_bits();
        assert!(changed.admit().is_err());

        let mut recurrent = recurrent_shape();
        recurrent.recurrence_state = 0;
        assert!(recurrent.admit().is_err());
        recurrent = recurrent_shape();
        recurrent.recurrence_key_heads = 0;
        assert!(recurrent.admit().is_err());
        recurrent = recurrent_shape();
        recurrent.recurrence_value_heads = 0;
        assert!(recurrent.admit().is_err());
        recurrent = recurrent_shape();
        recurrent.recurrence_value_heads = 3;
        assert!(recurrent.admit().is_err());
        recurrent = recurrent_shape();
        recurrent.recurrence_conv_kernel = 0;
        assert!(recurrent.admit().is_err());
        recurrent = recurrent_shape();
        recurrent.recurrence_full_attention_interval = recurrent.layers + 1;
        assert!(recurrent.admit().is_err());
        recurrent = recurrent_shape();
        recurrent.recurrence_reserved = 1;
        assert!(recurrent.admit().is_err());

        let mut unused_products = dense_shape();
        unused_products.layers = u64::MAX;
        unused_products.hidden = u64::MAX;
        unused_products.feed_forward = u64::MAX;
        unused_products.query_heads = u64::MAX - 3;
        unused_products.context = u64::MAX;
        assert!(unused_products.admit().is_ok());

        let mut recurrent_products = recurrent_shape();
        recurrent_products.layers = u64::MAX;
        recurrent_products.hidden = u64::MAX;
        recurrent_products.feed_forward = u64::MAX;
        recurrent_products.query_heads = u64::MAX - 3;
        recurrent_products.context = u64::MAX;
        recurrent_products.recurrence_state = u64::MAX;
        recurrent_products.recurrence_conv_kernel = u64::MAX;
        recurrent_products.recurrence_full_attention_interval = u64::MAX;
        assert!(recurrent_products.admit().is_ok());
    }

    /// **The routed block of ABI 40** (ADR-0066): absent means every word zero; present means positive
    /// counts, `top_k` at most `expert_count`, routed layers at most the layers, a shared width exactly
    /// when there are shared experts, and a zero reserved word.
    #[test]
    fn the_moe_block_is_admitted_by_its_rules() {
        use crate::plugin::repr::MoeShapeRepr;
        let olmoe = || {
            let mut shape = dense_shape();
            shape.layers = 16;
            shape.moe = MoeShapeRepr::of(Some(&tenta_core_types::MoeShape {
                expert_count: 64,
                top_k: 8,
                expert_width: 1024,
                shared_experts: 0,
                shared_width: 0,
                moe_layers: 16,
                shared_gate: false,
            }));
            shape
        };
        assert!(olmoe().admit().is_ok());
        assert_eq!(olmoe().moe.shape().map(|moe| moe.top_k), Some(8));
        assert_eq!(MoeShapeRepr::NONE.shape(), None);
        assert_eq!(MoeShapeRepr::of(None), MoeShapeRepr::NONE);
        let mut shared = olmoe();
        shared.moe.shared_experts = 2;
        shared.moe.shared_width = 512;
        assert!(shared.admit().is_ok());
        for (name, mutate) in [
            (
                "a present flag of two",
                (|m: &mut MoeShapeRepr| m.moe_present = 2) as fn(&mut MoeShapeRepr),
            ),
            ("no experts", |m| m.expert_count = 0),
            ("no used experts", |m| m.top_k = 0),
            ("more used than held", |m| m.top_k = 65),
            ("no expert width", |m| m.expert_width = 0),
            ("no routed layer", |m| m.moe_layers = 0),
            ("more routed layers than layers", |m| m.moe_layers = 17),
            ("a shared expert with no width", |m| m.shared_experts = 1),
            ("a shared width with no expert", |m| m.shared_width = 1),
            ("a shared gate of two", |m| m.shared_gate = 2),
            ("a shared gate with no shared expert", |m| m.shared_gate = 1),
        ] {
            let mut shape = olmoe();
            mutate(&mut shape.moe);
            assert!(shape.admit().is_err(), "{name}");
        }
        // ABI 47: a sigmoid-gated shared expert, the reserved word of ABI 40 (ADR-0068).
        shared.moe.shared_gate = 1;
        assert!(shared.admit().is_ok());
        assert_eq!(shared.moe.shape().map(|moe| moe.shared_gate), Some(true));
        // an absent block with any word set
        let mut absent = dense_shape();
        absent.moe.expert_count = 1;
        assert!(absent.admit().is_err());
        // the snapshot that embeds the shape admits it too
        let mut snapshot = admitted_snapshot();
        snapshot.shape = olmoe();
        assert!(snapshot.admit().is_ok());
    }

    /// **The stream block is admitted by its rules** (ABI 47, ADR-0068 section 13.1): all zero
    /// when absent; when present, positive geometry, indexer key heads that divide its heads, a
    /// table layer and a drafter below the layer count, and a zero reserved word. The host shape
    /// round-trips through it.
    #[test]
    fn the_stream_block_is_admitted_by_its_rules() {
        use crate::plugin::repr::StreamShapeRepr;
        let flash = tenta_core_types::StreamShape {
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
        };
        let streamed = || {
            let mut shape = dense_shape();
            shape.layers = 48;
            shape.stream = StreamShapeRepr::of(Some(&flash));
            shape
        };
        assert!(streamed().admit().is_ok());
        assert_eq!(streamed().stream.shape(), Some(flash));
        assert_eq!(StreamShapeRepr::NONE.shape(), None);
        assert_eq!(StreamShapeRepr::of(None), StreamShapeRepr::NONE);
        for (name, mutate) in [
            (
                "a present flag of two",
                (|m: &mut StreamShapeRepr| m.stream_present = 2) as fn(&mut StreamShapeRepr),
            ),
            ("no branches", |m| m.branches = 0),
            ("no branch rank", |m| m.branch_rank = 0),
            ("no indexer heads", |m| m.index_heads = 0),
            ("no indexer key heads", |m| m.index_kv_heads = 0),
            ("indexer key heads that do not divide", |m| {
                m.index_kv_heads = 3;
            }),
            ("no indexer head width", |m| m.index_head_dim = 0),
            ("no indexer budget", |m| m.index_budget = 0),
            ("no indexer block", |m| m.index_block = 0),
            ("no table rows", |m| m.table_rows = 0),
            ("no table width", |m| m.table_width = 0),
            ("no table heads", |m| m.table_heads = 0),
            ("no table convolution", |m| m.table_conv_kernel = 0),
            ("no table dilation", |m| m.table_conv_dilation = 0),
            ("a table layer past the layers", |m| m.table_layer = 48),
            ("a drafter as deep as the model", |m| m.draft_layers = 48),
            ("a reserved word", |m| m.reserved = 1),
        ] {
            let mut shape = streamed();
            mutate(&mut shape.stream);
            assert!(shape.admit().is_err(), "{name}");
        }
        let mut absent = dense_shape();
        absent.stream.table_rows = 1;
        assert!(absent.admit().is_err(), "an absent block with a word set");
        let mut snapshot = admitted_snapshot();
        snapshot.shape = streamed();
        assert!(snapshot.admit().is_ok());
    }

    /// A Gemma 4 12B-like shape (ABI 75): 48 layers, every sixth full; sliding layers 8 key heads of 256 over a window
    /// of 1,024, full layers 1 key head of 512; the shape's widest figures 8 key heads of 512.
    fn layered() -> ModelShapeRepr {
        let windowed: Vec<bool> = (0..48).map(|layer| (layer + 1) % 6 != 0).collect();
        let layout = tenta_core_types::KvLayout::new(
            &windowed,
            48,
            tenta_core_types::AttentionWidths {
                kv_elements: 8 * 256,
                head_dim: 256,
                rotated_pairs: 128,
                window: Some(1024),
            },
            tenta_core_types::AttentionWidths {
                kv_elements: 512,
                head_dim: 512,
                rotated_pairs: 64,
                window: None,
            },
        )
        .expect("the 12B's layout");
        let mut shape = dense_shape();
        shape.layers = 48;
        shape.query_heads = 16;
        shape.kv_heads = 8;
        shape.head_dim = 512;
        shape.kv_elements = 8 * 512;
        shape.rotary_dim = 512;
        shape.kv_layout = crate::plugin::repr::KvLayoutRepr::of(Some(&layout));
        shape
    }

    /// **The suppressed tokens block is pinned and admitted by its rules** (ABI 85, ADR-0013 amendment of 2026-12-17):
    /// two words and sixteen ids after the key/value layout block; all zero when the model names none; at most sixteen
    /// ids, ascending, distinct, below the vocabulary, every word past the count zero. `of` sorts and deduplicates.
    #[test]
    fn the_suppressed_tokens_block_is_pinned_and_admitted_by_its_rules() {
        use crate::plugin::repr::SuppressedTokensRepr;
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<SuppressedTokensRepr>(), 72);
        assert_eq!(offset_of!(ModelShapeRepr, suppressed), 448);
        assert_eq!(offset_of!(ModelShapeRepr, gdp), 520);
        assert_eq!(offset_of!(SuppressedTokensRepr, count), 0);
        assert_eq!(offset_of!(SuppressedTokensRepr, reserved), 4);
        assert_eq!(offset_of!(SuppressedTokensRepr, ids), 8);
        let block = SuppressedTokensRepr::of(&[40, 7, 40]).expect("two ids");
        assert_eq!(block.ids(), &[7, 40]);
        assert!(SuppressedTokensRepr::of(&(0..17).collect::<Vec<_>>()).is_none());
        let mut shape = dense_shape();
        assert!(shape.admit().is_ok());
        shape.suppressed = block;
        assert!(shape.admit().is_ok());
        for change in [
            (|block: &mut SuppressedTokensRepr| block.count = 17) as fn(&mut SuppressedTokensRepr),
            |block| block.reserved = 1,
            |block| block.ids[5] = 9,
            |block| block.ids.swap(0, 1),
            |block| block.ids[1] = 7,
            |block| block.ids[1] = 1 << 20,
        ] {
            let mut hostile = shape;
            change(&mut hostile.suppressed);
            assert!(hostile.admit().is_err(), "{:?}", hostile.suppressed);
        }
    }

    /// **The key/value layout block is pinned and admitted by its rules** (ABI 75, ADR-0013 amendment of 2026-12-06):
    /// fourteen words after the stream block; all zero when absent; when present, a layout `KvLayout::new` admits with no
    /// windowed bit past the layers, whose widest kind is the shape's `kv_heads` and `head_dim`. The host layout
    /// round-trips through it, and a snapshot carries it.
    #[test]
    fn the_kv_layout_block_is_pinned_and_admitted_by_its_rules() {
        use crate::plugin::repr::{AttentionKindRepr, KvLayoutRepr};
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<AttentionKindRepr>(), 32);
        assert_eq!(size_of::<KvLayoutRepr>(), 112);
        assert_eq!(offset_of!(ModelShapeRepr, kv_layout), 336);
        for (offset, expected) in [
            (offset_of!(KvLayoutRepr, layout_present), 0),
            (offset_of!(KvLayoutRepr, owning_layers), 8),
            (offset_of!(KvLayoutRepr, windowed_layers), 16),
            (offset_of!(KvLayoutRepr, windowed), 48),
            (offset_of!(KvLayoutRepr, full), 80),
            (offset_of!(AttentionKindRepr, kv_elements), 0),
            (offset_of!(AttentionKindRepr, head_dim), 8),
            (offset_of!(AttentionKindRepr, rotated_pairs), 16),
            (offset_of!(AttentionKindRepr, window), 24),
        ] {
            assert_eq!(offset, expected);
        }
        assert!(layered().admit().is_ok());
        let layout = layered().kv_layout.layout(48).expect("a layout");
        assert_eq!(KvLayoutRepr::of(Some(&layout)), layered().kv_layout);
        assert!(layout.is_windowed(0) && !layout.is_windowed(5) && layout.is_windowed(46));
        assert_eq!(layout.widest(), (8, 512));
        assert_eq!(KvLayoutRepr::NONE.layout(48), None);
        assert_eq!(KvLayoutRepr::of(None), KvLayoutRepr::NONE);
        for (name, mutate) in [
            (
                "a present flag of two",
                (|m: &mut KvLayoutRepr| m.layout_present = 2) as fn(&mut KvLayoutRepr),
            ),
            ("no owning layer", |m| m.owning_layers = 0),
            ("more owning layers than layers", |m| m.owning_layers = 49),
            ("a windowed bit past the layers", |m| {
                m.windowed_layers[0] |= 1 << 48;
            }),
            ("a windowed bit in the last word", |m| {
                m.windowed_layers[3] = 1;
            }),
            ("a windowed kind with no window", |m| m.windowed.window = 0),
            ("a full kind with a window", |m| m.full.window = 512),
            ("widest key heads that are not the shape's", |m| {
                m.windowed.kv_elements = 4 * 256;
            }),
            ("a widest head that is not the shape's", |m| {
                m.full.head_dim = 1024;
                m.full.kv_elements = 1024;
            }),
            ("elements that are not whole heads", |m| {
                m.full.kv_elements = 500;
            }),
            ("more rotated pairs than half a head", |m| {
                m.full.rotated_pairs = 257;
            }),
            ("an empty kind", |m| m.full = AttentionKindRepr::NONE),
            ("a shared layer no owning layer of its kind feeds", |m| {
                m.windowed_layers = [0; 4];
                m.windowed_layers[0] = 0b11111;
                m.owning_layers = 5;
            }),
        ] {
            let mut shape = layered();
            mutate(&mut shape.kv_layout);
            assert!(shape.admit().is_err(), "{name}");
        }
        // the shape's widest figures follow the block, not the other way: a shape that states other ones is refused
        let mut wider = layered();
        wider.kv_heads = 16;
        wider.kv_elements = 16 * 512;
        wider.query_heads = 16;
        assert!(wider.admit().is_err(), "a shape wider than its layout");
        let mut absent = dense_shape();
        absent.kv_layout.full.head_dim = 1;
        assert!(absent.admit().is_err(), "an absent block with a word set");
        // a layout of attention kinds states every layer's attention: a recurrence beside it is refused, the same
        // recurrence with no block admitted
        let mut recurrent = layered();
        recurrent.recurrence_present = 1;
        recurrent.recurrence_state = 128;
        recurrent.recurrence_key_heads = 2;
        recurrent.recurrence_value_heads = 4;
        recurrent.recurrence_conv_kernel = 4;
        recurrent.recurrence_full_attention_interval = 4;
        assert!(recurrent.admit().is_err(), "a layout beside a recurrence");
        recurrent.kv_layout = KvLayoutRepr::NONE;
        assert!(recurrent.admit().is_ok(), "the recurrence alone");
        // nor a routed block or a stream: the layout is read by dense engines alone; each admitted with no block
        let unit = crate::plugin::conformance::conformance_unit_shape();
        for (name, change) in [
            (
                "a layout beside a routed block",
                (|shape: &mut ModelShapeRepr, unit: &ModelShapeRepr| shape.moe = unit.moe)
                    as fn(&mut ModelShapeRepr, &ModelShapeRepr),
            ),
            ("a layout beside a stream", |shape, unit| {
                shape.stream = unit.stream;
            }),
        ] {
            let mut beside = layered();
            change(&mut beside, &unit);
            assert!(beside.admit().is_err(), "{name}");
            beside.kv_layout = KvLayoutRepr::NONE;
            assert!(beside.admit().is_ok(), "{name}, its block alone");
        }
        let mut snapshot = admitted_snapshot();
        snapshot.shape = layered();
        assert!(snapshot.admit().is_ok());
    }

    #[test]
    fn output_size_refusals_keep_their_operation_identity() {
        let pair = ModelLoadWorkspacePairRepr {
            struct_size: 0,
            load: ModelLoadHandle::new(7, 3),
            workspace: WorkspaceHandle::new(7, 3),
        };
        assert!(matches!(
            pair.admit(),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad
            })
        ));

        let capacity = WorkspaceCapacityRepr {
            struct_size: 0,
            served_window: 1,
            seats: 1,
            seats_reserved: 0,
            admission_padding: 0,
            pool_blocks: 1,
        };
        assert!(matches!(
            capacity.admit(),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetWorkspaceCapacity
            })
        ));

        let mut policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
            pool_reserved: 1,
            pool_value: 0,
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 1,
            seats_reserved: 0,
            selected_context: 1,
            prefill_chunk_tokens: 1,
        };
        assert!(matches!(
            policy.admit_for(GroupFunction::AttachWorkspace),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::AttachWorkspace
            })
        ));
        policy.pool_reserved = 0;
        assert!(policy.admit_for(GroupFunction::AttachWorkspace).is_ok());
    }

    #[test]
    fn typed_handles_may_share_raw_values_without_cross_type_inequality() {
        let pair = ModelLoadWorkspacePairRepr {
            struct_size: std::mem::size_of::<ModelLoadWorkspacePairRepr>(),
            load: ModelLoadHandle::new(7, 3),
            workspace: WorkspaceHandle::new(7, 3),
        };
        assert!(pair.admit().is_ok());
    }

    #[test]
    fn content_hash_requires_canonical_padding_schema_and_utf8() {
        let valid = canonical_hash("fixture-schema", 1, 9);
        assert!(valid.to_hash().is_ok());

        let mut padded = valid;
        padded.schema_name[valid.schema_name_len as usize] = 1;
        assert!(matches!(
            padded.to_hash(),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetDescriptor
            })
        ));

        let mut invalid_utf8 = valid;
        invalid_utf8.schema_name[0] = 0xff;
        assert!(matches!(
            invalid_utf8.to_hash(),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetDescriptor
            })
        ));

        let mut invalid_schema = valid;
        invalid_schema.schema_name[0] = b'F';
        assert!(invalid_schema.to_hash().is_err());

        let mut different_version = valid;
        different_version.schema_version = 2;
        let decoded = different_version.to_hash().unwrap();
        assert_eq!(decoded.domain().version(), 2);
        assert_ne!(decoded, valid.to_hash().unwrap());
    }

    #[test]
    fn nano_snapshot_requires_the_dedicated_shape_and_identity_domains() {
        let control = admitted_snapshot();
        control.admit().unwrap();
        let mut nano = control;
        nano.shape = ModelShapeRepr::nemochonk_nano();
        nano.shape_hash = canonical_hash("model-shape", 2, 4);
        nano.snapshot_hash = canonical_hash("model-snapshot", 2, 8);
        nano.source_artifact_hash = canonical_hash("gguf-artifact", 2, 3);
        assert!(nano.admit().is_err());
        nano.profile = ProfileRefRepr::new(
            "nemochonk-nano",
            1,
            control.profile.body_hash,
            control.profile.schema_ref,
        )
        .unwrap();
        nano.admit().unwrap();
        assert!(nano.shape.admit().is_err());
        nano.source_artifact_hash = canonical_hash("nemochonk-release", 1, 3);
        nano.admit().unwrap();
        nano.source_artifact_hash = canonical_hash("gguf-set", 2, 3);
        nano.admit().unwrap();
        for field in 0..10 {
            let mut bad = nano;
            match field {
                0 => bad.profile.version += 1,
                1 => bad.shape = control.shape,
                2 => bad.shape.gdp[0] ^= 1,
                3 => bad.source_artifact_hash = control.source_artifact_hash,
                4 => bad.source_artifact_hash = canonical_hash("gguf-set", 1, 3),
                5 => bad.shape_hash = canonical_hash("model-shape", 1, 4),
                6 => bad.snapshot_hash = canonical_hash("model-snapshot", 1, 8),
                7 => bad.shape_hash = nano.snapshot_hash,
                8 => bad.source_artifact_hash = canonical_hash("nemochonk-release", 2, 3),
                _ => bad.snapshot_hash = nano.shape_hash,
            }
            assert!(bad.admit().is_err(), "field {field}");
        }
    }

    #[test]
    fn snapshot_rejects_noncanonical_padding_in_each_direct_hash() {
        let snapshot = admitted_snapshot();
        assert!(snapshot.admit().is_ok());

        for field in 0..6 {
            let mut changed = snapshot;
            let hash = match field {
                0 => &mut changed.source_artifact_hash,
                1 => &mut changed.shape_hash,
                2 => &mut changed.pinned_model_hash,
                3 => &mut changed.pinned_processors_hash,
                4 => &mut changed.pinned_configuration_hash,
                5 => &mut changed.snapshot_hash,
                _ => unreachable!(),
            };
            hash.schema_name[hash.schema_name_len as usize] = 1;
            assert!(matches!(
                changed.admit(),
                Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::BeginModelLoad
                })
            ));
        }
    }

    #[test]
    fn context_admission_preserves_the_supplied_operation() {
        let valid = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: SecurityEnvelope {
                security_context: 1,
                tenant: 2,
            },
            device_incarnation: 3,
            source_operation: SourceOperationContext {
                struct_size: 64,
                revision: 1,
                reserved: 0,
                endpoint_id: 4,
                parent_incarnation: 5,
                row_id: 6,
                row_incarnation: 7,
                transport_incarnation: 8,
                operation_nonce: 9,
            },
        };
        assert!(valid.admit(GroupFunction::BeginModelLoad).is_ok());

        let mut malformed = valid;
        malformed.struct_size = 0;
        assert!(matches!(
            malformed.admit(GroupFunction::AttachWorkspace),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::AttachWorkspace
            })
        ));

        malformed = valid;
        malformed.security.tenant = 0;
        assert!(matches!(
            malformed.admit(GroupFunction::ReleaseWorkspace),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::ReleaseWorkspace
            })
        ));
    }
}
