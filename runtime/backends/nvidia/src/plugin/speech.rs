// =============================================================================
// File: speech.rs
// Description: ABI 31 group 32 `SpeechWindow` on NVIDIA (ADR-0060, the ADR-0013 amendment of 2026-10-27): the three words,
//              admitted as the batched step words are (the executable bound to exactly the seat's model and workspace),
//              each complete on return.
// Example: let table = speech::speech_window_table();
// =============================================================================

use crate::plugin::error::NvidiaResult;
use crate::plugin::ffi;
use crate::plugin::model_tables::admitted;
use crate::plugin::models::on_served;
use tenta_device::plugin::api::SpeechWindowApi;
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    CrossRegionRepr, ExecutableHandle, FeatureWindowRepr, SeatContextRepr,
};
use tenta_device::plugin::status::Status;

/// `encode_features` (group 32): one window of log-mel frames through the speech encoder into the seat's cross region;
/// the cross positions written.
extern "C" fn encode_features(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    window: *const FeatureWindowRepr,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let (Some(seat), Some(window)) = (ffi::read_in(seat), ffi::read_in(window)) else {
            return Status::INVALID;
        };
        if window.admit().is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        let word = GroupFunction::EncodeFeatures;
        // the values are borrowed for the call: a picture's segments each name all of them
        let ran = core_ffi::with_slice_bounded(word, window.frames_data, usize::MAX, |values| {
            Ok(run_encode(word, executable, &seat, &window, values))
        });
        match ran {
            Ok(Ok(written)) if ffi::write_out(out, written) => Status::OK,
            Ok(Err(refusal)) => refusal.cross(),
            Ok(Ok(_)) | Err(_) => Status::INVALID,
        }
    })
}

/// **One window through the speech encoder** (or the vision tower's image patches) into the seat's cross region, as the
/// word `function` (`encode_features`, or `enqueue_encode_features` which runs it at enqueue): the cross positions
/// written.
pub(crate) fn run_encode(
    function: GroupFunction,
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    window: &FeatureWindowRepr,
    values: &[f32],
) -> NvidiaResult<u64> {
    let budget =
        (window.cut_ms() > 0).then(|| std::time::Duration::from_millis(u64::from(window.cut_ms())));
    let grid = window
        .is_image()
        .then(|| (u32::from(window.grid_width), u32::from(window.grid_height)));
    admitted(function).and_then(|()| {
        on_served(
            function,
            |state| {
                let dev = state.device_of_model(seat.model)?;
                state.admit_binding(executable, seat)?;
                Ok((state.served(&dev, seat, function)?, ()))
            },
            |served, ()| match grid {
                Some(grid) => served.encode_image(
                    seat.slot,
                    (window.bins, window.frames),
                    grid,
                    (values, budget),
                ),
                None => served.encode_features(seat.slot, window.bins, window.frames, values),
            },
        )
    })
}

/// `get_cross_region` (group 32): the region a seat of the seat's model holds for the encoder's product.
extern "C" fn get_cross_region(seat: *const SeatContextRepr, out: *mut CrossRegionRepr) -> Status {
    crate::plugin::reason::word(|| {
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let result = admitted(GroupFunction::GetCrossRegion).and_then(|()| {
            on_served(
                GroupFunction::GetCrossRegion,
                |state| {
                    let dev = state.device_of_model(seat.model)?;
                    Ok((
                        state.served(&dev, &seat, GroupFunction::GetCrossRegion)?,
                        (),
                    ))
                },
                |served, ()| Ok(served.cross_region()),
            )
        });
        match result {
            Ok(region) if ffi::write_out(out, region) => Status::OK,
            Ok(_) => Status::INVALID,
            Err(refusal) => refusal.cross(),
        }
    })
}

/// `drop_cross` (group 32): releases the seat's cross region and the positions its decoder holds.
extern "C" fn drop_cross(seat: *const SeatContextRepr) -> Status {
    crate::plugin::reason::word(|| {
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let result = admitted(GroupFunction::DropCross).and_then(|()| {
            on_served(
                GroupFunction::DropCross,
                |state| {
                    let dev = state.device_of_model(seat.model)?;
                    Ok((state.served(&dev, &seat, GroupFunction::DropCross)?, ()))
                },
                |served, ()| served.drop_cross(seat.slot),
            )
        });
        match result {
            Ok(()) => Status::OK,
            Err(refusal) => refusal.cross(),
        }
    })
}

/// The three-word speech-window group (ABI 31).
pub(crate) fn speech_window_table() -> SpeechWindowApi {
    SpeechWindowApi {
        struct_size: std::mem::size_of::<SpeechWindowApi>(),
        encode_features: Some(encode_features),
        get_cross_region: Some(get_cross_region),
        drop_cross: Some(drop_cross),
    }
}
