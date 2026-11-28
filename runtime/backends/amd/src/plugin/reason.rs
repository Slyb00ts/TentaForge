// =============================================================================
// File: reason.rs
// Description: Why the last load, open or execution of a device was refused (ABI 42, group 39
//              `RefusalReason`): the closed code and the bounded detail a refusal of this backend
//              records, written into a fixed buffer with no allocation.
// Example: let record = reason::record_of(&refusal); // None for a caller's error
// =============================================================================

//! The record is one [`tenta_device::plugin::refusal::DeviceRefusalRecord`] a device, held in the
//! device's own entry ([`super::executor::AmdBackend::note_refusal`]) and overwritten by the next
//! refusal. Since ADR-0069 step 1 the record, the detail's cut, the words a code is read off and
//! the status map are the shared layer's (`tenta_device::plugin::refusal`); this file holds this
//! backend's facts only: [`AmdPluginRefusal::reason_rule`] (in `error.rs`) and the graph errors'
//! rules below. Building a record allocates nothing.
//!
//! A refusal that is the caller's (a stale or unknown handle, a call out of order, a draining
//! phase, a malformed struct, a seat still held) records nothing: it says nothing about the device
//! or the model, and it must not overwrite the reason a load was refused for.

#[cfg(test)]
use super::error::AmdPluginRefusal;
use super::graph::CardGraphError;
use tenta_device::plugin::refusal::{
    BackendRefusal, ReasonRule, RefusalClass, code_of_words, names_word,
};
use tenta_device::plugin::repr::RefusalReasonRepr as Reason;

/// The shared record's builders, under the names this backend's tests read them by.
#[cfg(test)]
pub(crate) use tenta_device::plugin::refusal::{record_of, record_of_text};

/// **The record a tensor-graph refusal leaves on its device** (`begin_graph_load` and the graph
/// paths of `write_model_chunk`, `seal_model` and `abort_model_load`), or `None` for a caller's
/// error: another context's handle, a handle released twice, a run that holds the load or a
/// queue it waits for. A refusal of the backend's own state is read as that refusal is.
#[cfg(test)]
#[must_use]
pub(crate) fn record_of_graph(error: &CardGraphError) -> Option<Reason> {
    record_of(error)
}

/// **A graph error's facts for the shared layer**: its class (an unsupported load, a handle
/// released twice and a queue held are its own), its group 39 rule and its sentence.
impl BackendRefusal for CardGraphError {
    fn class(&self) -> RefusalClass {
        match self {
            Self::Invalid(_) | Self::Leaf(_) => RefusalClass::Invalid,
            Self::Unsupported(_) => RefusalClass::Unsupported,
            Self::Busy(_) | Self::QueueHeld(_) => RefusalClass::Busy,
            Self::Denied => RefusalClass::Denied,
            Self::AlreadyReleased => RefusalClass::AlreadyReleased,
            Self::Admission(refusal) => {
                if refusal.is_unsupported() {
                    RefusalClass::Unsupported
                } else {
                    RefusalClass::Invalid
                }
            }
            Self::Backend(refusal) => refusal.refusal_class(),
            Self::Device(_) => RefusalClass::DeviceLost,
        }
    }

    fn reason_rule(&self) -> ReasonRule {
        use tenta_schedule::graph::GraphRefusal as G;
        match self {
            Self::Backend(refusal) => refusal.reason_rule(),
            Self::Denied | Self::AlreadyReleased | Self::QueueHeld(_) => ReasonRule::NoRecord,
            Self::Busy(why) if is_a_run_in_the_way(why) => ReasonRule::NoRecord,
            Self::Busy(_) => ReasonRule::Fixed(Reason::MEMORY),
            Self::Unsupported(what) => ReasonRule::Fixed(unsupported_graph_code(what)),
            Self::Invalid(_) | Self::Leaf(_) => ReasonRule::Fixed(Reason::OTHER),
            Self::Admission(refusal) => ReasonRule::Fixed(match refusal {
                G::WeightEncoding { .. } => Reason::UNSUPPORTED_ENCODING,
                G::DtypeNotRealized { .. } | G::DtypeMismatch { .. } => Reason::UNSUPPORTED_FORMAT,
                _ => Reason::OTHER,
            }),
            // the card's own words, read whole (not as the record cuts them)
            Self::Device(why) => ReasonRule::Fixed(code_of_words(why, Reason::OTHER)),
        }
    }

    fn write_detail(&self, out: &mut dyn std::fmt::Write) -> std::fmt::Result {
        match self {
            Self::Backend(refusal) => refusal.write_detail(out),
            // a caller's error records nothing, so its sentence is never asked for
            Self::Denied | Self::AlreadyReleased | Self::QueueHeld(_) => Ok(()),
            Self::Busy(why) => write!(out, "the graph load has no room: {why}"),
            Self::Unsupported(what) => write!(out, "the graph load is not run here: {what}"),
            Self::Invalid(what) => write!(out, "the graph call is malformed: {what}"),
            Self::Admission(refusal) => {
                write!(out, "the graph's admission refused it: {refusal:?}")
            }
            Self::Leaf(refusal) => {
                write!(out, "the graph's weights write was refused: {refusal:?}")
            }
            Self::Device(why) => write!(out, "the card refused the graph: {why}"),
        }
    }
}

/// A `BUSY` that a run of the load holds, or a queue that was waited for: retryable, the caller's
/// timing and not a reason of the device.
fn is_a_run_in_the_way(why: &str) -> bool {
    why.starts_with("a run holds") || why.contains("waited past its deadline")
}

/// The code of a graph load this backend does not run: a type its programs do not move is a
/// format, a class that can never hold the load is memory, and every limit of the programs is
/// another rule.
fn unsupported_graph_code(what: &str) -> u32 {
    if names_word(what, "can never hold") {
        Reason::MEMORY
    } else if names_word(what, "type") {
        Reason::UNSUPPORTED_FORMAT
    } else {
        Reason::OTHER
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A refusal of the engine records its rule and its own sentence; a caller's error records
    /// nothing.** `admit_shape`'s width refusal is an unsupported width, a driver's `ENOMEM` and a
    /// pool that is dry are memory, a precision refusal of an encoding is an unsupported encoding,
    /// and a stale handle, an unknown handle and a draining phase are not reasons.
    ///
    /// **Mutation.** Record a caller's error, or read every worded variant as `OTHER`: a row fails.
    #[test]
    fn a_refusal_names_its_rule_and_a_callers_error_names_none() {
        let code = |refusal: AmdPluginRefusal| record_of(&refusal).map(|record| record.code);
        assert_eq!(
            code(AmdPluginRefusal::ModelManifest(
                "the AMD backend's mixed engine (schedule class 1) does not run this model's \
                 shape: the AMD backend runs no hybrid of these widths yet"
                    .to_owned()
            )),
            Some(Reason::UNSUPPORTED_WIDTH)
        );
        assert_eq!(
            code(AmdPluginRefusal::Device(
                "Cannot allocate memory (os error 12)".to_owned()
            )),
            Some(Reason::MEMORY)
        );
        assert_eq!(
            code(AmdPluginRefusal::BeyondDeclaredLimit { asked: 2, limit: 1 }),
            Some(Reason::MEMORY)
        );
        assert_eq!(
            code(AmdPluginRefusal::PlacementUnanswered(
                "no reader of this backend reads the encoding pair 7/9".to_owned()
            )),
            Some(Reason::UNSUPPORTED_ENCODING)
        );
        assert_eq!(
            code(AmdPluginRefusal::ModelManifest(
                "an RMS epsilon of NaN is not finite and positive".to_owned()
            )),
            Some(Reason::OTHER)
        );
        assert_eq!(
            code(AmdPluginRefusal::StaleGeneration {
                expected: 1,
                observed: 2
            }),
            None
        );
        assert_eq!(
            code(AmdPluginRefusal::UnknownHandle(
                super::super::error::AmdHandleKind::Device
            )),
            None
        );
        assert_eq!(code(AmdPluginRefusal::LifecycleOutOfOrder), None);
        assert_eq!(code(AmdPluginRefusal::ModelLoadPoisoned), None);
        // a DSpine drafter over a head no rerank reads (window a49-dsone): `attach_drafter` records it
        assert_eq!(
            code(AmdPluginRefusal::VerifyRefused(
                "a DSpine drafter reads the target's head as BF16 or Q6_K rows and this target's \
                 head encoding is Q4"
                    .to_owned()
            )),
            Some(Reason::UNSUPPORTED_ENCODING)
        );
    }

    /// **The detail is the refusal's own sentence, cut at a character boundary at 256 bytes, zero
    /// after, and the record is one the host admits.** A sentence of two-byte characters whose
    /// 256th byte falls inside a character keeps 255 bytes; a short sentence is whole.
    ///
    /// **Mutation.** Cut at 256 bytes regardless of the boundary, or copy past the text: `admit`
    /// refuses the record, or the length is 256.
    #[test]
    fn the_detail_is_cut_at_a_character_boundary_and_admitted() {
        // an ASCII prefix of odd length, then two-byte characters: byte 256 falls inside one
        let refusal = AmdPluginRefusal::ModelManifest(format!("x{}", "é".repeat(300)));
        let sentence = refusal.to_string();
        assert!(!sentence.is_char_boundary(Reason::DETAIL_BYTES));
        let kept = Reason::DETAIL_BYTES - 1;
        let record = record_of(&refusal).expect("a manifest refusal is a reason");
        assert_eq!(record.detail_len as usize, kept);
        assert_eq!(record.text(), sentence.get(..kept));
        assert!(
            record
                .detail
                .get(kept..)
                .is_some_and(|tail| tail.iter().all(|&byte| byte == 0))
        );
        assert!(record.admit().is_ok(), "{:?}", record.admit());

        let short = record_of(&AmdPluginRefusal::SpanRefused("no span".to_owned()))
            .expect("a span refusal is a reason");
        assert_eq!(short.text(), Some("the device span refused: no span"));
        assert_eq!(short.code, Reason::OTHER);
        assert!(short.admit().is_ok());

        // a sentence written in several pieces stops at the first piece that does not fit whole
        let pieces = record_of(&AmdPluginRefusal::ModelChunkMismatch {
            tensor: "ü".repeat(200),
            leaf: 7,
        })
        .expect("a chunk mismatch is a reason");
        assert!(pieces.text().is_some());
        assert!(pieces.detail_len as usize <= Reason::DETAIL_BYTES);
        assert!(pieces.admit().is_ok());
    }

    /// **A tensor-graph refusal records its rule; a caller's graph error records nothing.** A
    /// weight encoding the graph programs do not read is an unsupported encoding, a type they do
    /// not move a format, a class that can never hold the load and a card without room memory, a
    /// backend refusal is read as that refusal; another context's handle, a handle released twice
    /// and a run in the way are not reasons.
    ///
    /// **Mutation.** Record `Denied` or a run in the way, or read every graph refusal as `OTHER`:
    /// a row fails.
    #[test]
    fn a_graph_refusal_names_its_rule_and_a_callers_graph_error_names_none() {
        use tenta_schedule::graph::GraphRefusal as G;
        let code = |error: CardGraphError| record_of_graph(&error).map(|record| record.code);
        assert_eq!(
            code(CardGraphError::Admission(G::WeightEncoding { weight: 3 })),
            Some(Reason::UNSUPPORTED_ENCODING)
        );
        assert_eq!(
            code(CardGraphError::Unsupported("a Cast between these types")),
            Some(Reason::UNSUPPORTED_FORMAT)
        );
        assert_eq!(
            code(CardGraphError::Unsupported(
                "the graph class can never hold this load"
            )),
            Some(Reason::MEMORY)
        );
        assert_eq!(
            code(CardGraphError::Unsupported(
                "a graph past the dispatches one batch carries"
            )),
            Some(Reason::OTHER)
        );
        assert_eq!(
            code(CardGraphError::Busy("the card's free memory is held")),
            Some(Reason::MEMORY)
        );
        assert_eq!(
            code(CardGraphError::Backend(AmdPluginRefusal::Device(
                "Cannot allocate memory (os error 12)".to_owned()
            ))),
            Some(Reason::MEMORY)
        );
        assert_eq!(
            code(CardGraphError::Backend(AmdPluginRefusal::StaleGeneration {
                expected: 1,
                observed: 2
            })),
            None
        );
        assert_eq!(code(CardGraphError::Denied), None);
        assert_eq!(code(CardGraphError::AlreadyReleased), None);
        assert_eq!(code(CardGraphError::QueueHeld(1)), None);
        assert_eq!(code(CardGraphError::Busy("a run holds the load")), None);
        let record = record_of_graph(&CardGraphError::Unsupported("profile version"))
            .expect("a load this backend does not run is a reason");
        assert_eq!(
            record.text(),
            Some("the graph load is not run here: profile version")
        );
        assert!(record.admit().is_ok());
    }

    /// **A record of a plan's `UNSUPPORTED` answer** carries the words' code where they name one
    /// and the fallback otherwise.
    #[test]
    fn a_text_record_takes_its_words_code_or_the_fallback() {
        let named = record_of_text(Reason::OTHER, &"the key encoding 77 is not computed");
        assert_eq!(named.code, Reason::UNSUPPORTED_ENCODING);
        assert!(named.admit().is_ok());
        let unnamed = record_of_text(Reason::UNSUPPORTED_ENCODING, &"role 9 is not computed");
        assert_eq!(unnamed.code, Reason::UNSUPPORTED_ENCODING);
        assert_eq!(unnamed.text(), Some("role 9 is not computed"));
    }
}
