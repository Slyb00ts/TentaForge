// =============================================================================
// File: arena.rs
// Description: A bump arena over one device allocation: aligned sub-ranges handed out until
//              `reset`, so a step allocates nothing from the driver.
// =============================================================================
use std::sync::Arc;

use super::ffi::{Card, DeviceBuffer, DeviceView, DriverError};

/// One allocation, carved into aligned ranges.
pub struct Arena {
    buffer: DeviceBuffer,
    used: usize,
}

/// The arena had no room for the request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaFull {
    pub requested: usize,
    pub free: usize,
}

impl Arena {
    pub fn new(card: &Arc<Card>, bytes: usize) -> Result<Self, DriverError> {
        Ok(Self {
            buffer: card.alloc(bytes)?,
            used: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.buffer.len()
    }

    pub fn used(&self) -> usize {
        self.used
    }

    /// The next `bytes` bytes, aligned to `align` (a power of two) from the buffer's start.
    pub fn alloc(&mut self, bytes: usize, align: usize) -> Result<DeviceView<'_>, ArenaFull> {
        assert!(align.is_power_of_two(), "alignment must be a power of two");
        let free = self.buffer.len().saturating_sub(self.used);
        let start = self.used.checked_add(align - 1).map(|v| v & !(align - 1));
        match start.and_then(|start| Some((start, start.checked_add(bytes)?))) {
            Some((start, end)) if end <= self.buffer.len() => {
                self.used = end;
                Ok(self.buffer.view(start, bytes).expect("range checked above"))
            }
            _ => Err(ArenaFull {
                requested: bytes,
                free,
            }),
        }
    }

    /// Gives every range back; views taken before are no longer reachable (they borrow the arena).
    pub fn reset(&mut self) {
        self.used = 0;
    }
}
