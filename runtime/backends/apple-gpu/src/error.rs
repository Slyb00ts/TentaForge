// =============================================================================
// File: error.rs
// Description: Typed refusals of the Apple GPU backend, each naming what was not served and why.
// Example: Err(MetalError::BufferTooLarge { requested, maximum })
// =============================================================================

use std::fmt;

/// Everything this backend refuses. A refusal before submission has no effect on the device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MetalError {
    /// The system has no Metal device.
    NoDevice,
    /// The GPU is older than the oldest Apple family this backend serves, or not an Apple GPU.
    UnsupportedFamily { found: Option<u32>, minimum: u32 },
    /// The device gave no command queue.
    NoQueue,
    /// A buffer of zero bytes: Metal answers nil for it, so it is refused by name first.
    EmptyBuffer,
    /// A buffer larger than the device's `maxBufferLength`.
    BufferTooLarge { requested: usize, maximum: usize },
    /// The device refused an allocation it was asked for.
    AllocationFailed { bytes: usize },
    /// Bytes copied into a buffer of a different length.
    LengthMismatch { expected: usize, actual: usize },
    /// The Metal compiler rejected the source; the text is the compiler's.
    Compile(String),
    /// The compiled library has no function of this name.
    MissingFunction(String),
    /// The device did not create a pipeline for the function.
    Pipeline { function: String, reason: String },
    /// The kernels here are written for 32-lane SIMD groups.
    UnsupportedSimdWidth { function: String, width: usize },
    /// A threadgroup larger than the pipeline allows, or of zero threads.
    InvalidThreadgroup { requested: usize, maximum: usize },
    /// A grid with no threadgroups.
    EmptyGrid,
    /// More arguments than a compute encoder has buffer slots.
    TooManyArguments { count: usize, maximum: usize },
    /// Inline bytes above the 4 KiB `setBytes` limit, or none.
    InvalidInlineBytes { bytes: usize },
    /// A kernel shape this backend does not compute.
    InvalidShape {
        kernel: &'static str,
        reason: String,
    },
    /// A buffer smaller than the shape needs.
    BufferTooSmall {
        argument: &'static str,
        needed: usize,
        actual: usize,
    },
    /// A kernel's parameter block of another size than the struct the compiler reflected for it.
    ParameterSize {
        function: String,
        index: usize,
        given: usize,
        expected: usize,
    },
    /// A checked dispatch's parameter block at an index the compiler's reflection gave no size for.
    ParameterUnreflected { function: String, index: usize },
    /// A view outside its buffer, empty, or at an offset that is not a multiple of four.
    InvalidView {
        offset: usize,
        length: usize,
        buffer: usize,
    },
    /// The command buffer did not complete; the text is Metal's.
    Execution(String),
    /// The matrix-unit kernels compiled but answered a known question wrong on this device.
    MatrixUnitSelfTest {
        device: String,
        case: String,
        detail: String,
    },
    /// A kernel every engine runs cannot be dispatched as written on this device, or answered a
    /// known question wrong: the device is refused when its kernels are compiled.
    KernelSelfTest {
        device: String,
        kernel: &'static str,
        detail: String,
    },
}

impl fmt::Display for MetalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDevice => write!(formatter, "the system has no Metal device"),
            Self::UnsupportedFamily { found, minimum } => match found {
                Some(found) => write!(
                    formatter,
                    "Apple GPU family {found} is older than the minimum, family {minimum}"
                ),
                None => write!(
                    formatter,
                    "the GPU is not an Apple GPU; family {minimum} is the minimum"
                ),
            },
            Self::NoQueue => write!(formatter, "the Metal device gave no command queue"),
            Self::EmptyBuffer => write!(formatter, "a buffer of zero bytes was requested"),
            Self::BufferTooLarge { requested, maximum } => write!(
                formatter,
                "a buffer of {requested} bytes exceeds the device maximum of {maximum}"
            ),
            Self::AllocationFailed { bytes } => {
                write!(
                    formatter,
                    "the device refused an allocation of {bytes} bytes"
                )
            }
            Self::LengthMismatch { expected, actual } => write!(
                formatter,
                "{actual} bytes were given for a buffer of {expected}"
            ),
            Self::Compile(reason) => {
                write!(formatter, "the Metal source did not compile: {reason}")
            }
            Self::MissingFunction(name) => {
                write!(formatter, "the library has no function `{name}`")
            }
            Self::Pipeline { function, reason } => {
                write!(formatter, "no pipeline for `{function}`: {reason}")
            }
            Self::UnsupportedSimdWidth { function, width } => write!(
                formatter,
                "`{function}` runs {width}-lane SIMD groups; its kernel is written for 32"
            ),
            Self::InvalidThreadgroup { requested, maximum } => write!(
                formatter,
                "a threadgroup of {requested} threads is outside 1..={maximum}"
            ),
            Self::EmptyGrid => write!(formatter, "a dispatch with no threadgroups"),
            Self::TooManyArguments { count, maximum } => {
                write!(
                    formatter,
                    "{count} arguments exceed the {maximum} buffer slots"
                )
            }
            Self::InvalidInlineBytes { bytes } => {
                write!(formatter, "{bytes} inline bytes are outside 1..=4096")
            }
            Self::MatrixUnitSelfTest {
                device,
                case,
                detail,
            } => write!(
                formatter,
                "the device {device} is refused: its matrix-unit kernels answer {case} wrong ({detail}); \
                 this backend serves M5-class (NAX) GPUs only"
            ),
            Self::KernelSelfTest {
                device,
                kernel,
                detail,
            } => write!(
                formatter,
                "the device {device} is refused: its `{kernel}` kernel {detail}"
            ),
            Self::InvalidShape { kernel, reason } => {
                write!(formatter, "`{kernel}` refuses the shape: {reason}")
            }
            Self::ParameterSize {
                function,
                index,
                given,
                expected,
            } => write!(
                formatter,
                "`{function}` takes a {expected}-byte parameter block at index {index} and was given \
                 {given} bytes"
            ),
            Self::ParameterUnreflected { function, index } => write!(
                formatter,
                "`{function}` was given a parameter block at index {index}, where the compiler \
                 reflected no buffer size, so it cannot be checked"
            ),
            Self::InvalidView {
                offset,
                length,
                buffer,
            } => write!(
                formatter,
                "a view of {length} bytes at offset {offset} does not fit a {buffer}-byte buffer \
                 on a four-byte boundary"
            ),
            Self::BufferTooSmall {
                argument,
                needed,
                actual,
            } => write!(
                formatter,
                "`{argument}` holds {actual} bytes where {needed} are needed"
            ),
            Self::Execution(reason) => write!(formatter, "the command buffer failed: {reason}"),
        }
    }
}

impl std::error::Error for MetalError {}
