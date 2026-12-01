// =============================================================================
// File: refusal.rs
// Description: The typed refusals of the processors (processors.md §8), each named by its rule, and the one internal error an answer can meet.
// Example: assert_eq!(Frame::new(FrameFormat::Rgb8, 0, 5, &[]).unwrap_err().rule(), "FrameExtent");
// =============================================================================

/// How a graph's output ports differ from a profile's (`ProfilePorts`, processors.md §5 and §8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortMismatch {
    /// The graph has a different number of output ports.
    Count,
    /// The port at this position has another name.
    Name,
    /// The port's element type is not the profile's (every decoder reads binary32).
    Element,
    /// The port's dimensions differ.
    Shape,
}

/// A processor's refusal. Every variant but [`TensorProcessorRefusal::NonFiniteAnswer`] is a rule of
/// processors.md §8; a refusal is returned before the buffer it bounds is allocated, and keeps
/// nothing (§11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorProcessorRefusal {
    /// A side is 0 or above 16,384, `w · h > 2²⁶`, or an NV12 side is odd.
    FrameExtent,
    /// The byte length differs from the format's (§3.1).
    FrameLength,
    /// A format the profile does not accept.
    FrameFormat,
    /// The graph's output ports differ from the profile's: at load, before any run; or a run's
    /// outputs differ from those ports.
    ProfilePorts {
        /// The first port that differs (for [`PortMismatch::Count`], the profile's port count).
        port: usize,
        /// How it differs.
        mismatch: PortMismatch,
    },
    /// The recognizer's class count differs from the dictionary length plus blank.
    CtcClasses,
    /// The recognizer has zero or more than 4,096 steps, or more than 65,536 classes.
    CtcExtent,
    /// The graph is not one the device pick can be appended to (a malformed model, or no output of that name).
    PickGraph,
    /// The model imports an operator set the device pick cannot be appended in (see [`crate::pick_graph::PICK_OPSETS`]).
    PickGraphOpset,
    /// The graph is not one a byte input can be given to (a malformed model, not exactly one image input, or a name of the edit already taken).
    ByteGraph,
    /// The model imports an operator set the byte input cannot be given in (see [`crate::byte_graph::BYTE_INPUT_OPSETS`]).
    ByteGraphOpset,
    /// The graph is not one the profile's cut can be made in (a malformed model, a named value no node writes, an output that is not
    /// computed from the cut's input, or a kept node that reads the model's own input; see [`crate::cut_graph::with_cut`]).
    CutGraph,
    /// The dictionary is not UTF-8.
    DictionaryEncoding,
    /// The dictionary file exceeds 1 MiB.
    DictionaryExtent,
    /// A threshold override outside `[0, 1]`, or NaN.
    Override,
    /// **Internal, never a refusal of the request's content**: a value of an answer was not
    /// finite after its final binary32 rounding (§5, rule 4). The clamps make this unreachable;
    /// the check exists so that a defect cannot write NaN or ∞ into an answer.
    NonFiniteAnswer,
}

impl TensorProcessorRefusal {
    /// The rule's name, as processors.md §8 and the goldens' `refusal` lines spell it.
    #[must_use]
    pub const fn rule(&self) -> &'static str {
        match self {
            Self::FrameExtent => "FrameExtent",
            Self::FrameLength => "FrameLength",
            Self::FrameFormat => "FrameFormat",
            Self::ProfilePorts { .. } => "ProfilePorts",
            Self::CtcClasses => "CtcClasses",
            Self::CtcExtent => "CtcExtent",
            Self::PickGraph => "PickGraph",
            Self::PickGraphOpset => "PickGraphOpset",
            Self::ByteGraph => "ByteGraph",
            Self::ByteGraphOpset => "ByteGraphOpset",
            Self::CutGraph => "CutGraph",
            Self::DictionaryEncoding => "DictionaryEncoding",
            Self::DictionaryExtent => "DictionaryExtent",
            Self::Override => "Override",
            Self::NonFiniteAnswer => "NonFiniteAnswer",
        }
    }
}

impl core::fmt::Display for TensorProcessorRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ProfilePorts { port, mismatch } => {
                write!(f, "ProfilePorts: port {port} differs ({mismatch:?})")
            }
            other => f.write_str(other.rule()),
        }
    }
}

impl std::error::Error for TensorProcessorRefusal {}
