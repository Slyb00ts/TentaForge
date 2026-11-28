//! **`GET /v1/models` and `GET /v1/models/{id}`**: the OpenAI model listing that clients, web UIs
//! and readiness checks probe before they send a request.
//!
//! Like the statistics route it is read-only, has no body and takes no media type, and the loop
//! that owns the entries answers it between two turns. Unlike it, the answer depends on who asks:
//! a model is listed to a caller only when [`crate::ServingEntry::check_model_visible`] admits the
//! name, which is the rule a `model` field is held to, so another tenant's model is absent from the
//! list and `404` on its own path exactly as a name nobody serves is.

use std::net::TcpStream;

use crate::auth::PresentedCredential;
use crate::error::{ServingRefusal, ServingResult};
use crate::keepalive::KeptConnection;
use crate::wire::escape;

/// The listing route. `GET /v1/models/{id}` is the same route with one path segment more.
pub const MODELS_ROUTE: (&str, &str) = ("GET", "/v1/models");

/// The `owned_by` every model object carries.
const OWNER: &str = "tentaforge";

/// **A `GET /v1/models[/{id}]` that was read and not yet answered**: the credential it presented,
/// the model it asked for (none for the list) and the connection to answer on.
pub struct ModelsAsk {
    pub credential: PresentedCredential,
    pub id: Option<String>,
    pub stream: TcpStream,
    pub connection: KeptConnection,
}

/// The `{id}` of a `GET /v1/models/{id}` target, percent-decoded, or `None` for any other target.
/// An empty id is not one.
#[must_use]
pub(crate) fn model_id_of(target: &str) -> Option<String> {
    let raw = target.strip_prefix(MODELS_ROUTE.1)?.strip_prefix('/')?;
    let mut bytes = Vec::with_capacity(raw.len());
    let mut rest = raw.bytes();
    while let Some(byte) = rest.next() {
        if byte != b'%' {
            bytes.push(byte);
            continue;
        }
        let high = rest.next().and_then(hex_digit)?;
        let low = rest.next().and_then(hex_digit)?;
        bytes.push(high << 4 | low);
    }
    String::from_utf8(bytes).ok().filter(|id| !id.is_empty())
}

const fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// **The names a caller may use, in the order given and each once** (replicas of one name are one
/// model). `visible` is the entry's check for one name: its undisclosing refusal hides the name,
/// and any other refusal (a missing or wrong credential) is the whole request's.
///
/// # Errors
/// The first refusal of `visible` that is not the undisclosing one.
pub fn visible_names<'a>(
    names: impl IntoIterator<Item = &'a str>,
    mut visible: impl FnMut(&str) -> ServingResult<()>,
) -> ServingResult<Vec<&'a str>> {
    let mut seen: Vec<&str> = Vec::new();
    for name in names {
        if seen.contains(&name) {
            continue;
        }
        match visible(name) {
            Ok(()) => seen.push(name),
            Err(ServingRefusal::RequestFieldUnknownVariant { field: "model", .. }) => {}
            Err(other) => return Err(other),
        }
    }
    Ok(seen)
}

/// One model object.
#[must_use]
pub fn model_json(name: &str, created: u64) -> String {
    format!(
        "{{\"id\":\"{}\",\"object\":\"model\",\"created\":{created},\"owned_by\":\"{OWNER}\"}}",
        escape(name)
    )
}

/// The list object.
#[must_use]
pub fn model_list_json(names: &[&str], created: u64) -> String {
    let data: Vec<String> = names.iter().map(|name| model_json(name, created)).collect();
    format!("{{\"object\":\"list\",\"data\":[{}]}}", data.join(","))
}

/// **The answer to a models ask**, from the names the caller may use: the list, the one object, or
/// the `404` for an id outside them.
///
/// # Errors
/// [`ServingRefusal::ModelNotFound`] for an id the caller may not use.
pub fn models_answer(id: Option<&str>, visible: &[&str], created: u64) -> ServingResult<String> {
    match id {
        None => Ok(model_list_json(visible, created)),
        Some(id) if visible.contains(&id) => Ok(model_json(id, created)),
        Some(id) => Err(ServingRefusal::ModelNotFound {
            named: id.to_owned(),
        }),
    }
}
