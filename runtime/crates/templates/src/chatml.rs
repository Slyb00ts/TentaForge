// =============================================================================
// File: chatml.rs
// Description: The ChatML rendering — a declared format rather than a program, run under the same
//              sandbox because a conversation is untrusted input too.
// Example: evaluate(&conversation, &permitted, session)?
// =============================================================================

//! ChatML is one of the template forms chapter 20 names, and it is the one that is *not* a program:
//! the rendering is the format. So there is no source to read and nothing to parse — which is why
//! [`crate::template::ConversationTemplate::new`] refuses a ChatML template that carries a body.
//!
//! It still runs inside the sandbox. The number of messages and their length come from a client,
//! and a conversation of five hundred long turns is an allocation somebody else chose; the session
//! meters it exactly as it meters a Jinja loop.
//!
//! The role names come from [`ChatRole::as_str`] and are not written again here. A second table of
//! role spellings is the shape this tree has been bitten by; there is one.

use crate::chat::{ChatRole, Conversation, RoleSet, message_text};
use crate::error::TemplateResult;
use crate::provenance::Provenance;
use std::ops::Range;
use tenta_processors::SandboxSession;

/// What opens a ChatML turn.
pub const TURN_OPEN: &str = "<|im_start|>";
/// What closes a ChatML turn.
pub const TURN_CLOSE: &str = "<|im_end|>";

/// Renders the conversation into the session's output.
///
/// `pub(crate)`, and reachable only from inside [`tenta_processors::Sandbox::run`], for the same
/// reason [`crate::jinja::evaluate`] is.
///
/// What it returns is the byte ranges of the session's output that a client wrote: each message's
/// text and a tool turn's name. The markers, the role names and the separators are this format's.
pub(crate) fn evaluate(
    conversation: &Conversation,
    permitted: &RoleSet,
    session: &mut SandboxSession,
) -> TemplateResult<Vec<Range<usize>>> {
    let mut content = Provenance::none();
    for message in conversation.messages() {
        session.step()?;
        permitted.require(message.role())?;
        session.emit(TURN_OPEN)?;
        session.emit(message.role().as_str())?;
        // A tool result says which tool produced it. The pairing is enforced by `ChatMessage::new`,
        // so a `tool` role here always has a name and no other role ever does.
        if message.role() == ChatRole::Tool
            && let Some(name) = message.tool_name()
        {
            session.emit(" ")?;
            let offset = session.output().len();
            session.emit(name)?;
            content.append(&Provenance::whole(name.len()), offset);
        }
        session.emit("\n")?;
        let (text, provenance) = message_text(message, session)?;
        let offset = session.output().len();
        session.emit(&text)?;
        content.append(&provenance, offset);
        session.release((text.len() as u64).saturating_add(provenance.byte_size()));
        session.emit(TURN_CLOSE)?;
        session.emit("\n")?;
    }
    Ok(content.ranges().to_vec())
}
