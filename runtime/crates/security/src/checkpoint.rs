// =============================================================================
// File: checkpoint.rs
// Description: The formats whose deserialization executes code, and the only legal way past them.
// Example: CheckpointFormat::PyTorchPickle.admit_for_deserialization()
// =============================================================================

//! Chapter 33 forbids executable deserialization of PyTorch and pickle checkpoints outright. Not
//! "with care", not "when the source is trusted": the format's deserializer runs code that the file
//! chooses, and the only legal route is conversion in an isolated process that admits data types
//! from an allowlist.
//!
//! So [`CheckpointFormat::admit_for_deserialization`] refuses **before** anything is parsed — it
//! takes the format, not the bytes — and there is no argument that makes it return `Ok`. The
//! converter process itself is not this crate's; what is here is the refusal and the allowlist the
//! converter's output is held to.

use crate::error::{SecurityRefusal, SecurityResult};
use std::collections::BTreeSet;
use std::fmt;

/// A checkpoint container format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CheckpointFormat {
    /// Tensors and metadata, no code.
    Safetensors,
    /// Tensors and metadata, no code.
    Gguf,
    /// A pickle stream. Deserializing it runs whatever the file says.
    PyTorchPickle,
    /// A zip of pickle streams. The same thing with a directory.
    PyTorchZip,
}

impl CheckpointFormat {
    pub const ALL: &'static [Self] = &[
        Self::Safetensors,
        Self::Gguf,
        Self::PyTorchPickle,
        Self::PyTorchZip,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Safetensors => "safetensors",
            Self::Gguf => "gguf",
            Self::PyTorchPickle => "a pytorch pickle checkpoint",
            Self::PyTorchZip => "a zipped pytorch checkpoint",
        }
    }

    /// Whether reading this format runs code the file chose.
    #[must_use]
    pub const fn deserialization_executes_code(self) -> bool {
        matches!(self, Self::PyTorchPickle | Self::PyTorchZip)
    }

    /// Whether this format may be deserialized in this process.
    ///
    /// Takes the format rather than the bytes, so the refusal happens before a byte is read. There
    /// is no parameter that turns the refusal off.
    pub fn admit_for_deserialization(self) -> SecurityResult<()> {
        if self.deserialization_executes_code() {
            return Err(SecurityRefusal::ExecutableDeserializationRefused { format: self });
        }
        Ok(())
    }
}

impl fmt::Display for CheckpointFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The data types a converted checkpoint may carry.
///
/// An allowlist, so a type nobody named is refused. A denylist would have to anticipate every class
/// a pickle can name, which is the property that makes pickle unsafe in the first place.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConversionAllowlist {
    names: BTreeSet<String>,
}

impl ConversionAllowlist {
    /// The types a converter may emit.
    #[must_use]
    pub fn of(names: &[&str]) -> Self {
        Self {
            names: names.iter().map(|name| (*name).to_owned()).collect(),
        }
    }

    /// Whether a converted object's type is admitted.
    pub fn admit(&self, name: &str) -> SecurityResult<()> {
        if self.names.contains(name) {
            return Ok(());
        }
        Err(SecurityRefusal::ConvertedTypeNotOnAllowlist {
            name: name.to_owned(),
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}
