// =============================================================================
// File: host.rs
// Description: The bounded host pool from P01, unchanged, now one concrete backend of one memory
//              space rather than the runtime's whole idea of memory.
// Example: HostMemory::new(4096)?.allocate(256)
// =============================================================================

//! This is the P01 code, moved and not rewritten. It knows nothing about spaces, tiers, leases or
//! transfers, and that is exactly its role now: [`crate::manager::HostPageablePool`] wraps it as
//! the allocator of one `HostPageable` space, and everything the memory runtime promises is built
//! *above* it rather than inside it.
//!
//! Its two tests are the P01 tests with their assertions untouched. They are the guard against the
//! migration quietly changing what the limit means.

use std::collections::BTreeMap;
use std::fmt;

pub const MAX_HOST_MEMORY_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LeaseId(u64);

#[derive(Debug)]
pub struct HostMemory {
    limit: usize,
    used: usize,
    next_id: u64,
    allocations: BTreeMap<LeaseId, Vec<u8>>,
}

impl HostMemory {
    pub fn new(limit: usize) -> Result<Self, MemoryError> {
        if limit == 0 || limit > MAX_HOST_MEMORY_BYTES {
            return Err(MemoryError::InvalidLimit);
        }
        Ok(Self {
            limit,
            used: 0,
            next_id: 0,
            allocations: BTreeMap::new(),
        })
    }

    pub fn allocate(&mut self, bytes: usize) -> Result<LeaseId, MemoryError> {
        if bytes == 0 {
            return Err(MemoryError::InvalidSize);
        }
        let new_used = self
            .used
            .checked_add(bytes)
            .ok_or(MemoryError::LimitExceeded)?;
        if new_used > self.limit {
            return Err(MemoryError::LimitExceeded);
        }
        let id = LeaseId(self.next_id);
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or(MemoryError::IdentifierExhausted)?;
        self.allocations.insert(id, vec![0; bytes]);
        self.used = new_used;
        Ok(id)
    }

    pub fn write(&mut self, id: LeaseId, offset: usize, bytes: &[u8]) -> Result<(), MemoryError> {
        let allocation = self
            .allocations
            .get_mut(&id)
            .ok_or(MemoryError::UnknownLease)?;
        let end = offset
            .checked_add(bytes.len())
            .ok_or(MemoryError::OutOfBounds)?;
        let destination = allocation
            .get_mut(offset..end)
            .ok_or(MemoryError::OutOfBounds)?;
        destination.copy_from_slice(bytes);
        Ok(())
    }

    pub fn read(&self, id: LeaseId) -> Result<&[u8], MemoryError> {
        self.allocations
            .get(&id)
            .map(Vec::as_slice)
            .ok_or(MemoryError::UnknownLease)
    }

    pub fn release(&mut self, id: LeaseId) -> Result<(), MemoryError> {
        let allocation = self
            .allocations
            .remove(&id)
            .ok_or(MemoryError::UnknownLease)?;
        self.used -= allocation.len();
        Ok(())
    }

    pub const fn used(&self) -> usize {
        self.used
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryError {
    InvalidLimit,
    InvalidSize,
    LimitExceeded,
    IdentifierExhausted,
    UnknownLease,
    OutOfBounds,
}

impl fmt::Display for MemoryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for MemoryError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leases_are_bounded_and_released() {
        let mut memory = HostMemory::new(8).expect("memory");
        let lease = memory.allocate(8).expect("lease");
        assert_eq!(memory.allocate(1), Err(MemoryError::LimitExceeded));
        memory.write(lease, 4, &[1, 2, 3, 4]).expect("write");
        assert_eq!(memory.read(lease).expect("read"), &[0, 0, 0, 0, 1, 2, 3, 4]);
        memory.release(lease).expect("release");
        assert_eq!(memory.used(), 0);
        assert_eq!(memory.release(lease), Err(MemoryError::UnknownLease));
    }

    #[test]
    fn invalid_ranges_fail_closed() {
        assert!(matches!(
            HostMemory::new(MAX_HOST_MEMORY_BYTES + 1),
            Err(MemoryError::InvalidLimit)
        ));
        let mut memory = HostMemory::new(4).expect("memory");
        let lease = memory.allocate(4).expect("lease");
        assert_eq!(
            memory.write(lease, usize::MAX, &[1]),
            Err(MemoryError::OutOfBounds)
        );
    }
}
