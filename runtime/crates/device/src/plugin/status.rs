// =============================================================================
// File: status.rs
// Description: The one value every ABI function returns, and the rule that a code this build does
//              not define is an error rather than a default.
// Example: Status::OK.into_result(GroupFunction::Create)?
// =============================================================================

use crate::plugin::error::{PluginRefusal, PluginResult};
use crate::plugin::groups::GroupFunction;
use std::fmt;

/// What an ABI function answered.
///
/// A `#[repr(transparent)]` `u32` so it crosses C as a plain integer, and a struct rather than an
/// enum for one reason: an enum with a value outside its variants is undefined behaviour the moment
/// it is read, and everything on the other side of this boundary is untrusted. So the value arrives
/// as an integer and [`Status::into_result`] is where it becomes meaning — or becomes
/// [`PluginRefusal::UnknownStatus`], which is the only honest answer for a code nobody defined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Status(pub u32);

impl Status {
    pub const OK: Self = Self(0);
    /// The argument was not usable: a null pointer, a length past a buffer, a malformed struct.
    pub const INVALID: Self = Self(1);
    /// The capability was not declared. Structured `Unsupported`, never "probably not".
    pub const UNSUPPORTED: Self = Self(2);
    /// Something is still live. An unload with an outstanding lease lands here.
    pub const BUSY: Self = Self(3);
    /// The backend is draining and takes no work.
    pub const DRAINING: Self = Self(4);
    /// The caller's generation is fenced.
    pub const STALE_GENERATION: Self = Self(5);
    /// The device is gone. A worker restart is this, by design.
    pub const DEVICE_LOST: Self = Self(6);
    /// The versions do not match.
    pub const VERSION_MISMATCH: Self = Self(7);
    /// The security context or tenant did not survive.
    pub const DENIED: Self = Self(8);
    /// The plugin panicked and the boundary caught it.
    pub const PANIC: Self = Self(9);
    /// The operation was cancelled.
    pub const CANCELLED: Self = Self(10);
    pub const ALREADY_RELEASED: Self = Self(11);
    /// A call that moves several seats failed **after** at least one part of it ran (ABI 30,
    /// `prefill_rows`, ADR-0058 amendment): the seats it named stand where nothing can say, and the
    /// host abandons every one of them. Never the answer of a call that refused before any effect;
    /// those answer the code of their refusal and leave every seat as it was.
    pub const PARTIAL: Self = Self(12);

    /// Every status this build defines, in code order. One list: the parser, the display and the
    /// structural test all read it.
    pub const ALL: [(Self, &'static str); 13] = [
        (Self::OK, "ok"),
        (Self::INVALID, "invalid"),
        (Self::UNSUPPORTED, "unsupported"),
        (Self::BUSY, "busy"),
        (Self::DRAINING, "draining"),
        (Self::STALE_GENERATION, "stale-generation"),
        (Self::DEVICE_LOST, "device-lost"),
        (Self::VERSION_MISMATCH, "version-mismatch"),
        (Self::DENIED, "denied"),
        (Self::PANIC, "panic"),
        (Self::CANCELLED, "cancelled"),
        (Self::ALREADY_RELEASED, "already-released"),
        (Self::PARTIAL, "partial"),
    ];

    /// The name of a status, or a refusal for a code this build does not define.
    pub fn name(self) -> PluginResult<&'static str> {
        for (status, name) in Self::ALL {
            if status == self {
                return Ok(name);
            }
        }
        Err(PluginRefusal::UnknownStatus { raw: self.0 })
    }

    #[must_use]
    pub const fn is_ok(self) -> bool {
        self.0 == Self::OK.0
    }

    /// Turns a status into a result, naming the function it came from.
    ///
    /// The function is part of the refusal because "the plugin returned 3" is not actionable and
    /// "queues.submit returned busy" is.
    pub fn into_result(self, function: GroupFunction) -> PluginResult<()> {
        // A code outside the table is refused before it is interpreted: reading an undefined code
        // as "some error" is how an unsupported answer becomes a retryable one.
        let _ = self.name()?;
        match self {
            Self::OK => Ok(()),
            Self::PANIC => Err(PluginRefusal::PluginPanicked { function }),
            // `Unsupported` from a function the registry admitted means the capability said the
            // path was there. That is the late-unsupported violation, not a routine refusal.
            Self::UNSUPPORTED => Err(PluginRefusal::LateUnsupported {
                group: function.group(),
                function,
            }),
            // Everything else is the plugin's own answer and is carried verbatim. The detailed
            // refusals — which lease was held, which generation is live — belong to the core side
            // that knows those numbers; inventing them here would put zeroes into an audit trail.
            other => Err(PluginRefusal::PluginRefused {
                function,
                status: other,
            }),
        }
    }
}

impl fmt::Display for Status {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.name() {
            Ok(name) => formatter.write_str(name),
            Err(_) => write!(formatter, "undefined-status({})", self.0),
        }
    }
}
