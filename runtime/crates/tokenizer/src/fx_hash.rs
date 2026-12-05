// =============================================================================
// File: fx_hash.rs
// Description: A multiply-rotate hasher for the vocabulary's tables, one multiply a word of key.
// Example: HashMap::<u64, Merge, FxBuildHasher>::default()
// =============================================================================

//! A hasher in the manner of `rustc-hash`'s Fx, written out here so that no dependency is added: each
//! word of the key is folded in as `hash = (hash.rotate_left(5) ^ word) * K` (`K` is `rustc-hash` 2's
//! multiplier), and the finished hash is rotated so that its best-mixed high bits land where the table
//! takes its bucket index.
//!
//! It is not resistant to chosen collisions, and needs not be: every table it hashes holds keys that
//! come from the model file (its spellings, its merge rules), fixed when the vocabulary is built. A
//! request's text only looks keys up, and a lookup cannot lengthen a table's probe sequences.

use std::hash::{BuildHasher, Hasher};

/// The multiplier of `rustc-hash`'s 64-bit Fx hasher.
const MULTIPLIER: u64 = 0xf135_7aea_2e62_a9c5;

/// Builds an [`FxHasher`] that starts from zero, so a key hashes the same in every table and run.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher { hash: 0 }
    }
}

/// The hasher state: one 64-bit word.
pub(crate) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(MULTIPLIER);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            self.add(u64::from_le_bytes(*word));
        }
        if !rest.is_empty() {
            // The tail is padded with zeros and tagged with its length, so `a` and `a\0` differ.
            let mut word = [0u8; 8];
            word[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(word) ^ ((rest.len() as u64) << 59));
        }
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.add(u64::from(value));
    }

    #[inline]
    fn write_u16(&mut self, value: u16) {
        self.add(u64::from(value));
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.add(u64::from(value));
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash.rotate_left(26)
    }
}

#[cfg(test)]
mod tests {
    use super::FxBuildHasher;
    use std::collections::HashMap;
    use std::hash::BuildHasher;

    #[test]
    fn equal_keys_hash_equal_and_near_keys_apart() {
        let hasher = FxBuildHasher;
        assert_eq!(
            hasher.hash_one(b"abc".as_slice()),
            hasher.hash_one(b"abc".as_slice())
        );
        let bytes = [
            b"a".as_slice(),
            b"a\0",
            b"b",
            b"ab",
            b"ba",
            b"abcdefgh",
            b"abcdefgh\0",
            b"abcdefghi",
        ];
        for (index, left) in bytes.iter().enumerate() {
            for right in &bytes[index + 1..] {
                assert_ne!(
                    hasher.hash_one(left),
                    hasher.hash_one(right),
                    "{left:?} {right:?}"
                );
            }
        }
        assert_ne!(hasher.hash_one((1u32, 2u32)), hasher.hash_one((2u32, 1u32)));
    }

    #[test]
    fn a_table_of_pair_keys_answers_every_key() {
        let mut table: HashMap<u64, u32, FxBuildHasher> = HashMap::default();
        for left in 0..300u64 {
            for right in 0..300u64 {
                table.insert(left << 32 | right, (left * 300 + right) as u32);
            }
        }
        for left in 0..300u64 {
            for right in 0..300u64 {
                assert_eq!(
                    table.get(&(left << 32 | right)),
                    Some(&((left * 300 + right) as u32))
                );
            }
        }
        assert_eq!(table.get(&(300u64 << 32)), None);
    }
}
