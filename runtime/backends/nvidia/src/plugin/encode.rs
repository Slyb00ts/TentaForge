// =============================================================================
// File: encode.rs
// Description: ABI 17 group 20 `ModelEncode` on NVIDIA (ADR-0043): the one `encode` word, admitted as the batched step
//              words are (the executable bound to exactly the seat's model and workspace), each input a whole sequence
//              answered into the caller's own `f32` storage.
// Example: let table = encode::model_encode_table();
// =============================================================================

use crate::plugin::error::NvidiaResult;
use crate::plugin::ffi;
use crate::plugin::models::on_served;
use crate::plugin::serving::NvidiaEncodeRequest;
use tenta_device::plugin::api::ModelEncodeApi;
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ENCODE_MAX_INPUTS, EncodeInputRepr, ExecutableHandle, MutSliceRepr, SeatContextRepr, SliceRepr,
};
use tenta_device::plugin::status::Status;

/// The inputs of a call, copied out of the caller's memory after every length is held to the model's window.
fn requests(inputs: &[EncodeInputRepr], window: usize) -> Result<Vec<NvidiaEncodeRequest>, Status> {
    let mut owned = Vec::with_capacity(inputs.len());
    for input in inputs {
        if input.admit().is_err() {
            return Err(Status::INVALID);
        }
        if window != 0 && input.tokens.len > window {
            return Err(Status::INVALID);
        }
        let (Ok(tokens), Ok(select)) = (
            core_ffi::read_slice(GroupFunction::Encode, input.tokens),
            core_ffi::read_slice(GroupFunction::Encode, input.select),
        ) else {
            return Err(Status::INVALID);
        };
        owned.push(NvidiaEncodeRequest {
            tokens,
            select,
            output: input.output,
        });
    }
    Ok(owned)
}

/// The longest input the model takes, after the seat and executable are admitted.
fn window_of(executable: ExecutableHandle, seat: &SeatContextRepr) -> NvidiaResult<(usize, bool)> {
    crate::plugin::model_tables::admitted(GroupFunction::Encode)?;
    on_served(
        GroupFunction::Encode,
        |state| {
            let dev = state.device_of_model(seat.model)?;
            state.admit_binding(executable, seat)?;
            Ok((state.served(&dev, seat, GroupFunction::Encode)?, ()))
        },
        |served, ()| Ok(served.encode_window()),
    )
}

/// `encode` (group 20): each input a whole sequence on a borrowed empty seat, each answer into the caller's own storage.
extern "C" fn encode(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    inputs: SliceRepr<EncodeInputRepr>,
    outputs: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let Ok(inputs) = core_ffi::with_slice_bounded(
            GroupFunction::Encode,
            inputs,
            ENCODE_MAX_INPUTS,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        // the counts first, then the lengths, then the copies
        if outputs.len != inputs.len() {
            return Status::INVALID;
        }
        let Ok(destinations) = core_ffi::with_slice_bounded(
            GroupFunction::Encode,
            outputs,
            ENCODE_MAX_INPUTS,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        let (window, first) = match window_of(executable, &seat) {
            Ok(answers) => answers,
            Err(refusal) => return refusal.cross(),
        };
        // ABI 68: only the post-norm encoder lays out the first position; any other model refuses the code by name
        // before any work
        if !first && tenta_device::plugin::repr::names_first_hidden(&inputs) {
            return Status::UNSUPPORTED;
        }
        let owned = match requests(&inputs, window) {
            Ok(owned) => owned,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(status) = ffi::with_out_rows(&destinations, |words| {
            let result = on_served(
                GroupFunction::Encode,
                |state| {
                    let dev = state.device_of_model(seat.model)?;
                    state.admit_binding(executable, &seat)?;
                    Ok((state.served(&dev, &seat, GroupFunction::Encode)?, ()))
                },
                |served, ()| served.encode(seat.slot, &owned, words),
            );
            match result {
                Ok(written) if ffi::write_out(out, written) => Status::OK,
                Ok(_) => Status::INVALID,
                Err(refusal) => refusal.cross(),
            }
        }) else {
            return Status::INVALID;
        };
        status
    })
}

/// The one-word encode group (ADR-0043).
pub(crate) fn model_encode_table() -> ModelEncodeApi {
    ModelEncodeApi {
        struct_size: std::mem::size_of::<ModelEncodeApi>(),
        encode: Some(encode),
    }
}
