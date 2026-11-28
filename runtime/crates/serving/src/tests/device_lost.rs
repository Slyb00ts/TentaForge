//! TF-P02-113: a lost or fenced backend is a server failure, never a client error.

use crate::error::ServingRefusal;
use crate::stream::write_error_event;
use crate::wire::{WireDialect, write_chat_refusal, write_refusal};
use tenta_device::plugin::{GroupFunction, PluginRefusal, Status};
use tenta_request_runtime::error::StepCommitRefusal;

fn lost() -> ServingRefusal {
    ServingRefusal::DeviceLost {
        subject: "plugin adapter execute on decode",
        reason: "rank 2 timed out".to_owned(),
    }
}

fn lost_in_flow() -> ServingRefusal {
    ServingRefusal::Flow(StepCommitRefusal::ExecutorDeviceLost {
        refusal: "plugin adapter execute on decode: rank 2 timed out".to_owned(),
    })
}

/// The status table: each error class and the status it is answered with. A step that lost the
/// device is `503` whichever vocabulary carries it; a step the executor merely refused stays what
/// it was; capacity waits stay `429`; invalid requests stay `400`.
#[test]
fn each_error_class_has_its_status() {
    let table: Vec<(&str, ServingRefusal, u16, Option<&str>)> = vec![
        ("device lost (typed)", lost(), 503, Some("device_lost")),
        (
            "device lost (in the flow)",
            lost_in_flow(),
            503,
            Some("device_lost"),
        ),
        (
            "ordinary executor refusal in the flow",
            ServingRefusal::Flow(StepCommitRefusal::Executor {
                refusal: "x".to_owned(),
            }),
            400,
            None,
        ),
        (
            "executor refusal",
            ServingRefusal::ExecutorRefused {
                subject: "s",
                reason: "r".to_owned(),
            },
            500,
            None,
        ),
        (
            "pool wait",
            ServingRefusal::KvPoolExhausted {
                wanted_blocks: 0,
                room_blocks: 0,
            },
            429,
            None,
        ),
        (
            "request larger than the pool",
            ServingRefusal::KvPoolNeverFits {
                needed_blocks: 9,
                pool_blocks: 1,
                ring_blocks: 0,
            },
            400,
            None,
        ),
        (
            "invalid field",
            ServingRefusal::RequestFieldMissing { field: "model" },
            400,
            None,
        ),
    ];
    for (name, refusal, status, code) in table {
        assert_eq!(refusal.http_status(), status, "{name}");
        assert_eq!(refusal.machine_code(), code, "{name}");
    }
    // No Retry-After for a lost device: nothing here knows when it returns.
    assert_eq!(lost().retry_after_seconds(), None);
    assert_eq!(lost_in_flow().retry_after_seconds(), None);
}

/// Which plugin refusals are a lost device: `DEVICE_LOST`, a lost worker and the poisoned
/// lifecycle are; a busy or invalid answer is not.
#[test]
fn plugin_refusals_that_mean_a_lost_device() {
    let refused = |status| PluginRefusal::PluginRefused {
        function: GroupFunction::Execute,
        status,
    };
    for (refusal, expected) in [
        (refused(Status::DEVICE_LOST), true),
        (PluginRefusal::StatePoisoned, true),
        (PluginRefusal::WorkerLost { incarnation: 3 }, true),
        (refused(Status::BUSY), false),
        (refused(Status::INVALID), false),
        (
            PluginRefusal::PluginPanicked {
                function: GroupFunction::Execute,
            },
            false,
        ),
    ] {
        assert_eq!(
            crate::execute::plugin_device_lost(&refusal),
            expected,
            "{refusal:?}"
        );
    }
}

/// The SSE error event: the native one carries `code` beside `status`, the chat one carries a
/// `server`-class `api_error` type with the same code; both keep the existing message.
#[test]
fn the_error_event_carries_the_code() {
    for refusal in [lost(), lost_in_flow()] {
        assert_eq!(
            write_refusal(&refusal),
            r#"{"error":"unavailable","status":503,"code":"device_lost"}"#
        );
        assert_eq!(
            write_chat_refusal(&refusal),
            r#"{"error":{"message":"unavailable","type":"api_error","param":null,"code":"device_lost","status":503}}"#
        );
        let mut native = Vec::new();
        write_error_event(&mut native, &refusal, WireDialect::Native).expect("write");
        assert_eq!(
            String::from_utf8(native).expect("utf8"),
            "event: error\ndata: {\"error\":\"unavailable\",\"status\":503,\"code\":\"device_lost\"}\n\n"
        );
        let mut chat = Vec::new();
        write_error_event(&mut chat, &refusal, WireDialect::ChatCompletions).expect("write");
        let text = String::from_utf8(chat).expect("utf8");
        assert!(
            text.starts_with("data: {\"error\":{") && text.contains("\"code\":\"device_lost\"")
        );
    }
    // A refusal with no code keeps the old bytes exactly.
    let invalid = ServingRefusal::RequestFieldMissing { field: "model" };
    assert_eq!(
        write_refusal(&invalid),
        r#"{"error":"bad request","status":400}"#
    );
    assert!(write_chat_refusal(&invalid).contains(r#""code":null"#));
}

/// Seat words (reserve, truncate, release, prefix and swap words) classify a plugin refusal by the
/// same rule as step words, so the request after a loss meets the same 503.
#[test]
fn seat_words_classify_the_same_way() {
    let refused = |status| PluginRefusal::PluginRefused {
        function: GroupFunction::Execute,
        status,
    };
    let lost = crate::execute::plugin_refused("reserving a seat", &refused(Status::DEVICE_LOST));
    assert_eq!(lost.http_status(), 503);
    assert_eq!(lost.machine_code(), Some("device_lost"));
    let poisoned =
        crate::execute::plugin_refused("reserving a seat", &PluginRefusal::StatePoisoned);
    assert_eq!(poisoned.http_status(), 503);
    let invalid = crate::execute::plugin_refused("reserving a seat", &refused(Status::INVALID));
    assert_eq!(invalid.http_status(), 500);
    assert_eq!(invalid.machine_code(), None);
}
