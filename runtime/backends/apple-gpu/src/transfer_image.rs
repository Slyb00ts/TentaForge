// =============================================================================
// File: transfer_image.rs
// Description: What a pool's blocks are on Metal as a transfer image states them (the shared form's card:
//              layers and one block's key and value bytes), and the zeroing byte image a park to host memory
//              copies a seat into. The image format itself is the shared codec's
//              (`tenta_pool_runtime::transfer`, ADR-0069 step 3).
// Example: let shape = engine.transfer_shape()?; let bytes = shape.block_pair_bytes();
// =============================================================================

/// **What a pool's blocks are, as an image states it**: how many attention layers and how many
/// bytes one block of one layer's keys (or values) is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TransferShape {
    pub(crate) layers: u32,
    /// The bytes of one block of one layer's keys, and of one layer's values.
    pub(crate) key_block: u32,
    pub(crate) value_block: u32,
}

impl TransferShape {
    /// The block sizes of a key plane and of a value plane, as the block copies take them. Only
    /// the engines ask, and they exist on Apple Silicon alone; elsewhere this would be dead code.
    #[cfg(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn plane_bytes(self) -> (usize, usize) {
        (self.key_block as usize, self.value_block as usize)
    }

    /// The bytes of one block of every layer's keys and values.
    pub(crate) fn block_pair_bytes(self) -> Option<u64> {
        u64::from(self.layers)
            .checked_mul(u64::from(self.key_block).checked_add(u64::from(self.value_block))?)
    }
}

/// **A byte image that zeroes itself when it goes**: a parked seat's copy holds one
/// tenant's key/value bytes, which the next allocation must not find.
pub(crate) struct ImageBytes(Vec<u8>);

impl ImageBytes {
    /// **Room for `bytes` bytes, or `None`** where the host's memory refuses it: the caller answers
    /// a miss, never a fence.
    pub(crate) fn with_capacity(bytes: usize) -> Option<Self> {
        let mut image = Vec::new();
        image.try_reserve_exact(bytes).ok()?;
        Some(Self(image))
    }

    /// An image that takes over `bytes` (and zeroes them when it goes). Only the hybrid engine
    /// builds one, and it exists on Apple Silicon alone; elsewhere this would be dead code.
    #[cfg(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) const fn from_vec(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    pub(crate) fn extend(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.0
    }
}

impl std::fmt::Debug for ImageBytes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "ImageBytes({} bytes)", self.0.len())
    }
}

impl Drop for ImageBytes {
    fn drop(&mut self) {
        self.0.fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::ImageBytes;

    /// **An image zeroes itself and refuses what memory cannot hold.**
    #[test]
    fn an_image_is_room_taken_fallibly() {
        let mut image = ImageBytes::with_capacity(8).expect("eight bytes");
        image.extend(&[0, 0, 0, 7, 0, 0, 0, 0]);
        assert_eq!(image.bytes(), &[0, 0, 0, 7, 0, 0, 0, 0]);
        assert_eq!(image.len(), 8);
        assert!(ImageBytes::with_capacity(usize::MAX / 2).is_none());
    }
}
