// =============================================================================
// File: error.rs
// Description: Typed refusals of the Core ML / Neural Engine path, each naming what was not served.
// Example: Err(CoreMlError::ShapeMismatch { expected: vec![1, 256], actual: vec![255] })
// =============================================================================

use std::fmt;

/// Everything this crate refuses. A refusal raised before a Core ML call has no effect on Core ML;
/// a refusal that carries Core ML's text reports the `NSError` it answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreMlError {
    /// A program shape with a zero or overflowing dimension, or a weight of the wrong length.
    InvalidProgram { reason: String },
    /// The encoded model would exceed the inline-weight ceiling of this writer.
    ProgramTooLarge { bytes: usize, maximum: usize },
    /// A value that is not finite or does not fit the array's element type.
    ValueOutOfRange { index: usize, value: String },
    /// This system lacks a Core ML class or message the path needs; the text names it.
    UnsupportedSystem(String),
    /// A path that is not valid UTF-8 or contains NUL, so it cannot become an `NSURL`.
    InvalidPath(String),
    /// Core ML did not compile the model; the text is Core ML's.
    Compile(String),
    /// Core ML did not load the compiled model; the text is Core ML's.
    Load(String),
    /// An input whose element count (`actual`, one number) does not fill its shape, or a
    /// multi-array Core ML made with another shape than the one asked for.
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    /// Core ML did not create a multi-array; the text is Core ML's.
    Array(String),
    /// The prediction failed; the text is Core ML's.
    Prediction(String),
    /// The model answered no multi-array under this output name.
    MissingOutput(String),
    /// An output of an element type this path does not read; the value is `MLMultiArrayDataType`.
    UnsupportedOutputType(isize),
    /// A multi-array whose shape and strides do not address its buffer consistently.
    ArrayLayout { reason: String },
    /// Core ML returned from a byte-access message without calling the handler.
    HandlerNotCalled,
}

impl fmt::Display for CoreMlError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidProgram { reason } => write!(formatter, "invalid program: {reason}"),
            Self::ProgramTooLarge { bytes, maximum } => write!(
                formatter,
                "an encoded model of {bytes} bytes exceeds the inline ceiling of {maximum}"
            ),
            Self::ValueOutOfRange { index, value } => write!(
                formatter,
                "element {index} ({value}) is not representable in the array's element type"
            ),
            Self::UnsupportedSystem(what) => {
                write!(formatter, "this system does not provide {what}")
            }
            Self::InvalidPath(path) => write!(formatter, "the path `{path}` is not usable"),
            Self::Compile(reason) => {
                write!(formatter, "Core ML did not compile the model: {reason}")
            }
            Self::Load(reason) => write!(formatter, "Core ML did not load the model: {reason}"),
            Self::ShapeMismatch { expected, actual } => write!(
                formatter,
                "shape {actual:?} was given where {expected:?} is required"
            ),
            Self::Array(reason) => write!(formatter, "no multi-array was created: {reason}"),
            Self::Prediction(reason) => write!(formatter, "the prediction failed: {reason}"),
            Self::MissingOutput(name) => {
                write!(
                    formatter,
                    "the model answered no multi-array named `{name}`"
                )
            }
            Self::UnsupportedOutputType(code) => write!(
                formatter,
                "an output of multi-array data type {code:#x} is not read by this path"
            ),
            Self::ArrayLayout { reason } => {
                write!(
                    formatter,
                    "the multi-array layout is inconsistent: {reason}"
                )
            }
            Self::HandlerNotCalled => write!(
                formatter,
                "Core ML returned from a byte-access message without calling its handler"
            ),
        }
    }
}

impl std::error::Error for CoreMlError {}
