// =============================================================================
// File: jpeg/error.rs
// Description: The decoder's typed refusals and their mapping onto the `image-decode` v1 refusals.
// Example: return Err(JpegError::Malformed("a JPEG Huffman code no table defines"));
// =============================================================================

use crate::image::ImageRefusal;

/// Why the decoder refused a file the header walk admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JpegError {
    /// The file breaks the format (the text names where): `ImageMalformed`.
    Malformed(&'static str),
    /// A feature `image-decode` v1 does not decode: `ImageUnsupported`.
    Unsupported(&'static str),
    /// The allocator refused a funded buffer of this many bytes: `ImageAllocation`.
    Allocation(u64),
}

impl From<JpegError> for ImageRefusal {
    fn from(error: JpegError) -> Self {
        match error {
            JpegError::Malformed(what) => Self::Malformed(what),
            JpegError::Unsupported(what) => Self::Unsupported(what),
            JpegError::Allocation(bytes) => Self::Allocation { bytes },
        }
    }
}

/// A zeroed buffer of `len` elements, its allocation refused as [`JpegError::Allocation`].
pub(crate) fn zeroed<T: Copy + Default>(len: usize) -> Result<Vec<T>, JpegError> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len).map_err(|_| {
        JpegError::Allocation((len as u64).saturating_mul(core::mem::size_of::<T>() as u64))
    })?;
    buffer.resize(len, T::default());
    Ok(buffer)
}
