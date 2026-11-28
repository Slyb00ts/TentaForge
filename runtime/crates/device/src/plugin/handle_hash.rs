// =============================================================================
// File: handle_hash.rs
// Description: A fixed-seed integer hasher for the host's bounded, handle-keyed maps.
// Example: let map: HandleMap<EventKey, EventRecord> = HandleMap::default();
// =============================================================================

//! **The hasher the host's handle-keyed maps use, and why it is not `RandomState`.**
//!
//! Every map this module is used for is keyed by handles the host itself minted or by the opaque
//! `(raw, generation)` words a plugin gave back for them, and every one of them is **bounded**: an
//! adapter generation holds at most `MAX_LIVE_EVENTS_PER_ADAPTER_GENERATION` live and pending
//! events together, at most `MAX_HOST_DEVICE_RECORDS` devices and at most `MAX_HOST_MODEL_RECORDS`
//! models and workspaces, and ADR-0036 bounds what a wait leaves behind. `EventRecordCounts`
//! witnesses those bounds and keeps witnessing them: nothing here changes what is counted.
//!
//! `RandomState` buys one thing — a seed an adversary cannot predict, so that chosen keys cannot be
//! made to collide into a linear chain. That defence is priced for a map an untrusted party can
//! grow without limit. Here the party choosing the raw words is the plugin the host is calling, the
//! map it could aim at holds at most sixty-four entries, and the worst a total collision does is
//! turn a sixty-four-entry probe into a sixty-four-entry walk of words the host compares for
//! equality anyway. It is not an integrity check, not an authority check and not a bound: refusals,
//! admission, deduplication and retention are decided by the records, never by the hash.
//!
//! What it costs is paid on every call. A decode step performs dozens of lookups across these maps
//! and a SipHash-1-3 round per lookup is the largest single item the ADR-0034 Stage 3 S5 profile
//! attributes to the host (`evidence/TF-P02-029/stage3-s5-2026-09-22.md` §7). A `HashMap`'s answers
//! do not depend on its hasher — only its probe order does — so this substitution cannot change an
//! answer, and the full existing admission, replay and event matrix is the witness that it does
//! not.
//!

use std::hash::{BuildHasher, Hasher};

/// A `HashMap` over handles, with this module's hasher.
pub(crate) type HandleMap<K, V> = std::collections::HashMap<K, V, HandleHashBuilder>;

/// A `HashSet` over handles, with this module's hasher.
pub(crate) type HandleSet<K> = std::collections::HashSet<K, HandleHashBuilder>;

/// The fixed seed. A constant, not a secret: see the module note.
const SEED: u64 = 0x517c_c1b7_2722_0a95;

/// The finalizer's multiplier (`splitmix64`'s), which is what gives the low bits of the digest the
/// avalanche a `HashMap`'s bucket index and control byte both read.
const FINAL: u64 = 0xd6e8_feb8_6659_fd93;

/// A multiply-rotate hasher over the integer words a derived `Hash` writes.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HandleHasher(u64);

impl HandleHasher {
    #[inline]
    fn mix(&mut self, value: u64) {
        self.0 = (self.0 ^ value).wrapping_mul(SEED).rotate_left(29);
    }
}

impl Hasher for HandleHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut digest = self.0;
        digest ^= digest >> 32;
        digest = digest.wrapping_mul(FINAL);
        digest ^= digest >> 29;
        digest
    }

    /// The byte path, for a key that is not made of integers. Nothing this module is used for takes
    /// it today; it is written whole rather than left to trap, because a `Hasher` that refuses a
    /// shape would be a hasher whose answer depends on the key's spelling.
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, remainder) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.mix(u64::from_le_bytes(*chunk));
        }
        let mut tail = [0_u8; 8];
        tail.get_mut(..remainder.len())
            .unwrap_or_default()
            .copy_from_slice(remainder);
        self.mix(u64::from_le_bytes(tail));
        self.mix(bytes.len() as u64);
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.mix(u64::from(value));
    }

    #[inline]
    fn write_u16(&mut self, value: u16) {
        self.mix(u64::from(value));
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.mix(u64::from(value));
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.mix(value);
    }

    #[inline]
    fn write_u128(&mut self, value: u128) {
        self.mix(value as u64);
        self.mix((value >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.mix(value as u64);
    }

    #[inline]
    fn write_i8(&mut self, value: i8) {
        self.write_u8(value as u8);
    }

    #[inline]
    fn write_i16(&mut self, value: i16) {
        self.write_u16(value as u16);
    }

    #[inline]
    fn write_i32(&mut self, value: i32) {
        self.write_u32(value as u32);
    }

    #[inline]
    fn write_i64(&mut self, value: i64) {
        self.write_u64(value as u64);
    }

    #[inline]
    fn write_i128(&mut self, value: i128) {
        self.write_u128(value as u128);
    }

    #[inline]
    fn write_isize(&mut self, value: isize) {
        self.write_usize(value as usize);
    }
}

/// The `BuildHasher` of [`HandleHasher`]: one fixed seed, so a map's probe order is a function of
/// its keys alone and a test that walks one is reproducible.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HandleHashBuilder;

impl BuildHasher for HandleHashBuilder {
    type Hasher = HandleHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        HandleHasher(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest_of<T: std::hash::Hash>(value: &T) -> u64 {
        HandleHashBuilder.hash_one(value)
    }

    /// Equal keys hash equally — the only property a `HashMap` requires of a hasher, and the one
    /// that makes this substitution answer-preserving.
    #[test]
    fn equal_keys_have_equal_digests() {
        assert_eq!(digest_of(&(7_u64, 9_u64)), digest_of(&(7_u64, 9_u64)));
        assert_eq!(digest_of(&"queue"), digest_of(&"queue"));
    }

    /// The words a handle is made of do not cancel: `(raw, generation)` pairs that differ in either
    /// half, and consecutive raws — which is what a decode step mints — land apart.
    #[test]
    fn handle_words_do_not_collide_in_the_shapes_the_host_mints() {
        assert_ne!(digest_of(&(1_u64, 2_u64)), digest_of(&(2_u64, 1_u64)));
        let digests = (0..512_u64)
            .map(|raw| digest_of(&(raw, 1_u64)))
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(digests.len(), 512, "consecutive raw handles collided");
        let buckets = (0..512_u64)
            .map(|raw| digest_of(&(raw, 1_u64)) % 64)
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(
            buckets.len(),
            64,
            "the low bits of the digest do not spread"
        );
    }

    /// A map keyed with it answers what a map keyed with `RandomState` answers.
    #[test]
    fn a_map_answers_what_the_default_hasher_answers() {
        let mut fast: HandleMap<(u64, u64), u64> = HandleMap::default();
        let mut default: std::collections::HashMap<(u64, u64), u64> =
            std::collections::HashMap::new();
        for raw in 0..256_u64 {
            fast.insert((raw, raw % 3), raw * 2);
            default.insert((raw, raw % 3), raw * 2);
        }
        for raw in 0..300_u64 {
            assert_eq!(fast.get(&(raw, raw % 3)), default.get(&(raw, raw % 3)));
        }
        for raw in (0..256_u64).step_by(7) {
            assert_eq!(
                fast.remove(&(raw, raw % 3)),
                default.remove(&(raw, raw % 3))
            );
        }
        assert_eq!(fast.len(), default.len());
    }
}
