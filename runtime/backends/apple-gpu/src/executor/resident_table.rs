// =============================================================================
// File: resident_table.rs
// Description: A fallible fixed-capacity backing for resident model controls and replay acknowledgements.
// Example: let mut table = ResidentTable::new(); table.prepare()?;
// =============================================================================

use crate::refusal::{AppleHandleKind, AppleRefusal, AppleResult};

pub(super) const RESIDENT_CONTROL_SLOTS: usize = 1024;

pub(super) struct ResidentTable<T> {
    entries: Vec<(u64, T)>,
}

impl<T> ResidentTable<T> {
    pub(super) const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub(super) fn prepare(&mut self) -> AppleResult<()> {
        if self.entries.capacity() < RESIDENT_CONTROL_SLOTS {
            self.entries
                .try_reserve_exact(RESIDENT_CONTROL_SLOTS - self.entries.len())
                .map_err(|_| AppleRefusal::StillHeld(AppleHandleKind::Model))?;
        }
        if self.entries.capacity() != RESIDENT_CONTROL_SLOTS {
            self.clear();
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        Ok(())
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        self.entries.capacity() * std::mem::size_of::<(u64, T)>()
    }

    pub(super) fn planned_bytes() -> usize {
        RESIDENT_CONTROL_SLOTS * std::mem::size_of::<(u64, T)>()
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn get(&self, key: &u64) -> Option<&T> {
        self.entries
            .iter()
            .find(|(raw, _)| raw == key)
            .map(|(_, value)| value)
    }

    pub(super) fn get_mut(&mut self, key: &u64) -> Option<&mut T> {
        self.entries
            .iter_mut()
            .find(|(raw, _)| raw == key)
            .map(|(_, value)| value)
    }

    pub(super) fn contains_key(&self, key: &u64) -> bool {
        self.get(key).is_some()
    }

    pub(super) fn admit_new(&self, key: u64) -> AppleResult<()> {
        if !self.contains_key(&key) && self.entries.len() == RESIDENT_CONTROL_SLOTS {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        Ok(())
    }

    pub(super) fn insert(&mut self, key: u64, value: T) -> Option<T> {
        if let Some(existing) = self.get_mut(&key) {
            return Some(std::mem::replace(existing, value));
        }
        assert!(self.entries.len() < RESIDENT_CONTROL_SLOTS);
        assert!(self.entries.len() < self.entries.capacity());
        self.entries.push((key, value));
        None
    }

    pub(super) fn remove(&mut self, key: &u64) -> Option<T> {
        let index = self.entries.iter().position(|(raw, _)| raw == key)?;
        Some(self.entries.remove(index).1)
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &T> {
        self.entries.iter().map(|(_, value)| value)
    }

    pub(super) fn values_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.entries.iter_mut().map(|(_, value)| value)
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (&u64, &T)> {
        self.entries.iter().map(|(raw, value)| (raw, value))
    }

    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(super) fn iter_mut(&mut self) -> impl Iterator<Item = (&u64, &mut T)> {
        self.entries.iter_mut().map(|(raw, value)| (&*raw, value))
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(&u64, &mut T) -> bool) {
        self.entries.retain_mut(|(raw, value)| keep(raw, value));
    }

    pub(super) fn clear(&mut self) {
        self.entries = Vec::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_backing_refuses_an_extra_row_and_preserves_every_prior_record() {
        let mut table = ResidentTable::<u64>::new();
        table.prepare().expect("fallible backing");
        assert_eq!(
            table.allocated_bytes(),
            ResidentTable::<u64>::planned_bytes()
        );
        for raw in 1..=RESIDENT_CONTROL_SLOTS as u64 {
            table.admit_new(raw).expect("an admitted slot");
            table.insert(raw, raw * 7);
        }
        assert_eq!(
            table.admit_new(RESIDENT_CONTROL_SLOTS as u64 + 1),
            Err(AppleRefusal::StillHeld(AppleHandleKind::Model))
        );
        assert_eq!(table.len(), RESIDENT_CONTROL_SLOTS);
        for raw in 1..=RESIDENT_CONTROL_SLOTS as u64 {
            assert_eq!(table.get(&raw), Some(&(raw * 7)));
        }
        table
            .admit_new(1)
            .expect("existing record needs no new slot");
        assert_eq!(table.insert(1, 13), Some(7));
        assert_eq!(table.get(&1), Some(&13));
        assert_eq!(
            table.allocated_bytes(),
            ResidentTable::<u64>::planned_bytes()
        );
        table.clear();
        assert_eq!(
            table.allocated_bytes(),
            0,
            "refund follows actual backing drop"
        );
    }
}
