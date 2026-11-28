// =============================================================================
// File: original_source_request_geometry.rs
// Description: Exercises original invocation request geometry without constructing source bodies or financial authority.
// Example: cargo test -p tenta-device --test original_source_request_geometry
// =============================================================================

use std::ffi::OsString;
use tenta_device::plugin::{
    OriginalSourceControlRequestClass, OriginalSourceControlRequestRefusal,
    OriginalSourceControlRequests,
};

#[test]
fn empty_original_invocation_refuses_without_a_body() {
    assert!(matches!(
        OriginalSourceControlRequests::for_original_invocation::<u64>(&[]),
        Err(OriginalSourceControlRequestRefusal::EmptyInvocation)
    ));
}

#[test]
fn executable_only_keeps_one_planned_slot_without_held_backing() {
    let argv = [OsString::from("tenta")];
    let original = argv[0].as_encoded_bytes().as_ptr();
    let request = OriginalSourceControlRequests::for_original_invocation::<u64>(&argv)
        .expect("original executable geometry");
    assert_eq!(request.row_count(), 1);
    assert_eq!(request.held_body_backing(), None);
    assert_eq!(
        request.classification(),
        OriginalSourceControlRequestClass::PlannedCapacity
    );
    assert_eq!(argv[0].as_encoded_bytes().as_ptr(), original);
    assert_eq!(argv[0], "tenta");
}

#[test]
fn bounded_full_invocation_retains_words_and_exact_request_site_accounting() {
    let argv = [
        OsString::from("tenta"),
        OsString::from("run"),
        OsString::from("--model"),
        OsString::from("first.gguf"),
        OsString::from("--model"),
        OsString::from("second.gguf"),
    ];
    let pointers = argv.each_ref().map(|word| word.as_encoded_bytes().as_ptr());
    let request = OriginalSourceControlRequests::for_original_invocation::<std::rc::Rc<u64>>(&argv)
        .expect("bounded original invocation geometry");
    assert_eq!(request.row_count(), argv.len());
    assert_eq!(request.held_body_backing(), None);
    assert_eq!(
        request.classification(),
        OriginalSourceControlRequestClass::PlannedCapacity
    );
    let fixed = [
        request.rows_layout(),
        request.core_layout(),
        request.endpoint_cause_layout(),
        request.registration_layout(),
    ]
    .iter()
    .map(|layout| u64::try_from(layout.size()).unwrap())
    .sum::<u64>();
    assert_eq!(
        request.requested_bytes(),
        fixed + u64::try_from(request.model_begin_reply_layout().size()).unwrap() * 6
    );
    assert_eq!(
        argv.each_ref().map(|word| word.as_encoded_bytes().as_ptr()),
        pointers
    );
    assert_eq!(argv[3], "first.gguf");
    assert_eq!(argv[5], "second.gguf");
}

#[test]
fn actual_bounded_argv_refuses_typed_row_layout_overflow_without_instantiating_body() {
    const LARGE_BODY_BYTES: usize = 1_usize << (usize::BITS - 4);
    type LargeBody = [u8; LARGE_BODY_BYTES];
    let argv = [
        OsString::from("tenta"),
        OsString::from("run"),
        OsString::from("--model"),
        OsString::from("first.gguf"),
        OsString::from("--model"),
        OsString::from("second.gguf"),
        OsString::from("--model"),
        OsString::from("third.gguf"),
    ];
    let pointers = argv.each_ref().map(|word| word.as_encoded_bytes().as_ptr());
    assert!(matches!(
        OriginalSourceControlRequests::for_original_invocation::<LargeBody>(&argv),
        Err(OriginalSourceControlRequestRefusal::Overflow)
    ));
    assert_eq!(
        argv.each_ref().map(|word| word.as_encoded_bytes().as_ptr()),
        pointers
    );
    assert_eq!(argv.len(), 8);
    assert_eq!(argv[7], "third.gguf");
}
