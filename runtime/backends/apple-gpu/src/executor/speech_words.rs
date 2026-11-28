// =============================================================================
// File: speech_words.rs
// Description: ABI 31 group 32 on Metal (ADR-0013 amendment of 2026-10-27, ADR-0060): one window of log-mel frames through the speech encoder into a seat's cross region, the region a seat of the model needs, and its release.
// Example: backend.encode_features(executable, &seat, &window)?; backend.drop_cross(&seat)?;
// =============================================================================

//! **The encoder keeps its product in the seat.** `encode_features` runs the encoder over one window
//! and leaves the cross keys and values of every decoder layer in the seat's buffers; the decoder's
//! steps (`execute`, `step_rows`, `prefill_rows`) attend to them. Every rule is admitted before any
//! work, and a refusal has no effect.

use super::seat_words::slot;
use super::{AppleBackend, AppleRefusal, AppleResult};
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    CrossRegionRepr, ExecutableHandle, FeatureWindowInput, SeatContextRepr,
};

impl AppleBackend {
    /// Runs the encoder on `window` into the seat's cross region and answers the cross positions
    /// written.
    pub(crate) fn encode_features(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        window: &FeatureWindowInput<'_>,
    ) -> AppleResult<u64> {
        window
            .admit()
            .map_err(|_| AppleRefusal::MalformedStruct("FeatureWindowRepr"))?;
        let (model, device) = self.encode_model(executable, seat, GroupFunction::EncodeFeatures)?;
        let index = slot(seat.slot)?;
        let device = self
            .devices
            .get(&device)
            .ok_or(AppleRefusal::UnknownHandle(super::AppleHandleKind::Device))?;
        let arena = &self
            .models
            .get(&model)
            .ok_or(AppleRefusal::UnknownHandle(super::AppleHandleKind::Model))?
            .arena;
        let engine = self.engines.get_mut(&model).ok_or(AppleRefusal::NoEngine(
            "the engine was released inside this call",
        ))?;
        engine
            .engine
            .encode_features(&device.device, arena, index, window)
            .map(|positions| positions as u64)
    }

    /// The half rows a tower seat holds, as bytes: what a test compares with the reference.
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn tower_rows_for_test(&self, seat: &SeatContextRepr) -> Option<Vec<u8>> {
        let model = seat.model.0.raw;
        self.engine_of(model)
            .ok()?
            .tower_rows(slot(seat.slot).ok()?)
    }

    /// What a seat of the seat's model must hold for a cross region.
    pub(crate) fn get_cross_region(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AppleResult<CrossRegionRepr> {
        let model = self.admit_seat(seat, GroupFunction::GetCrossRegion)?;
        Ok(self.engine_of(model)?.cross_region())
    }

    /// Releases the seat's cross region and the positions its decoder holds.
    pub(crate) fn drop_cross(&mut self, seat: &SeatContextRepr) -> AppleResult<()> {
        let model = self.admit_seat(seat, GroupFunction::DropCross)?;
        let index = slot(seat.slot)?;
        let engine = self.engines.get_mut(&model).ok_or(AppleRefusal::NoEngine(
            "the engine was released inside this call",
        ))?;
        engine.engine.drop_cross(index)
    }
}
