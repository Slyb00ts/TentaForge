// =============================================================================
// File: canonical.rs
// Description: The one canonical byte encoding this crate hashes, and the domain-separated
//              digest built on top of it.
// Example: CanonicalWriter::new().tag(1).u64(4096).hash(schema("tensor-quant-spec", 1)?)
// =============================================================================

use crate::error::{NumericError, NumericResult};
use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

/// Builds a schema identity for a name this crate writes down itself.
///
/// The name is a literal in this crate and always canonical, so the refusal never fires. It is
/// still propagated instead of unwrapped: a crate that unwraps "because it cannot happen" is one
/// edit away from a panic on a path that reads external data.
pub(crate) fn schema(name: &str, version: u32) -> NumericResult<SchemaId> {
    SchemaId::new(name, version).map_err(NumericError::Core)
}

/// A length-prefixed, tag-separated encoder.
///
/// Everything this crate hashes goes through it, so two bodies that differ in any clause differ in
/// their bytes. Variable-length parts carry their length, and every variant carries its tag, so no
/// pair of distinct bodies can encode to the same run of bytes by re-reading one field as another.
#[derive(Clone, Debug, Default)]
pub(crate) struct CanonicalWriter {
    bytes: Vec<u8>,
    counting: bool,
    count: Option<u64>,
}

impl CanonicalWriter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn counting() -> Self {
        Self {
            bytes: Vec::new(),
            counting: true,
            count: Some(0),
        }
    }

    pub(crate) fn encoded_len(&self) -> Option<u64> {
        if self.counting {
            self.count
        } else {
            u64::try_from(self.bytes.len()).ok()
        }
    }

    fn write(&mut self, value: &[u8]) {
        if self.counting {
            self.count = self.count.and_then(|count| {
                u64::try_from(value.len())
                    .ok()
                    .and_then(|size| count.checked_add(size))
            });
        } else {
            self.bytes.extend_from_slice(value);
        }
    }

    pub(crate) fn tag(&mut self, tag: u8) -> &mut Self {
        self.write(&[tag]);
        self
    }

    pub(crate) fn u8(&mut self, value: u8) -> &mut Self {
        self.write(&[value]);
        self
    }

    pub(crate) fn u16(&mut self, value: u16) -> &mut Self {
        self.write(&value.to_be_bytes());
        self
    }

    pub(crate) fn u32(&mut self, value: u32) -> &mut Self {
        self.write(&value.to_be_bytes());
        self
    }

    pub(crate) fn u64(&mut self, value: u64) -> &mut Self {
        self.write(&value.to_be_bytes());
        self
    }

    pub(crate) fn i32(&mut self, value: i32) -> &mut Self {
        self.write(&value.to_be_bytes());
        self
    }

    /// A float clause of a numeric contract.
    ///
    /// Encoded by its bits, not by its decimal form: two thresholds that print the same and are
    /// not the same number must not hash the same, and a threshold that is not a number at all is
    /// refused where it is built rather than silently hashed here.
    pub(crate) fn f64(&mut self, value: f64) -> &mut Self {
        self.write(&value.to_bits().to_be_bytes());
        self
    }

    pub(crate) fn bool(&mut self, value: bool) -> &mut Self {
        self.write(&[u8::from(value)]);
        self
    }

    pub(crate) fn text(&mut self, value: &str) -> &mut Self {
        self.u64(value.len() as u64);
        self.write(value.as_bytes());
        self
    }

    pub(crate) fn digest(&mut self, hash: &ContentHash) -> &mut Self {
        self.text(hash.domain().name());
        self.u32(hash.domain().version());
        self.write(hash.digest());
        self
    }

    pub(crate) fn body(&self) -> &[u8] {
        &self.bytes
    }

    /// The domain-separated content hash of what has been written.
    ///
    /// The domain prefix goes into the digest, not only into the type that carries it, so two
    /// bodies of different schemas cannot produce the same thirty-two bytes in the first place.
    pub(crate) fn hash(&self, domain: SchemaId) -> ContentHash {
        let mut hasher = Sha256::new();
        hasher.update(domain.canonical_prefix());
        hasher.update(&self.bytes);
        let digest: [u8; 32] = hasher.finalize().into();
        ContentHash::new(domain, digest)
    }
}

#[cfg(test)]
mod counting_tests {
    use super::*;
    fn compare(encode: impl Fn(&mut CanonicalWriter)) {
        let mut ordinary = CanonicalWriter::new();
        let mut counted = CanonicalWriter::counting();
        encode(&mut ordinary);
        encode(&mut counted);
        assert_eq!(counted.encoded_len(), Some(ordinary.body().len() as u64));
        assert!(counted.body().is_empty());
        assert_eq!(counted.bytes.capacity(), 0);
    }
    #[test]
    fn counting_uses_original_encoders_for_every_scalar_element_role_and_block_declaration() {
        use crate::{NumericRegistry, NumericRole, NumericRoleSet, SemanticBody};
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        for name in crate::STANDARD_FORMAT_ALIASES {
            let id = crate::standard_alias(&registry, name).expect("ID");
            compare(|writer| id.encode(writer));
            let entry = registry.resolve(&id).expect("entry");
            compare(|writer| {
                writer.digest(&entry.body_hash().expect("hash"));
            });
            match entry.body() {
                SemanticBody::NumericFormat(body) => {
                    compare(|writer| body.descriptor().encode(writer));
                    compare(|writer| body.roles().encode(writer));
                    compare(|writer| {
                        body.descriptor().encode(writer);
                        body.roles().encode(writer);
                    });
                }
                SemanticBody::LiteralCodebook(body) => {
                    compare(|writer| crate::element::encode_element(body.element(), writer));
                    compare(|writer| body.roles().encode(writer));
                    compare(|writer| body.encode(writer));
                }
                SemanticBody::BlockStorage(body) => {
                    compare(|writer| body.encode(writer));
                }
                SemanticBody::AffineFamily(body) => {
                    compare(|writer| body.encode(writer));
                }
                _ => {}
            }
        }
        for roles in [
            &[NumericRole::Storage][..],
            &[NumericRole::Compute][..],
            &[NumericRole::Accumulator][..],
            &[
                NumericRole::Storage,
                NumericRole::Compute,
                NumericRole::Accumulator,
            ][..],
        ] {
            let roles = NumericRoleSet::new(roles).expect("roles");
            compare(|writer| roles.encode(writer));
        }
        compare(|writer| {
            writer
                .tag(3)
                .u8(255)
                .u16(65535)
                .u32(u32::MAX)
                .u64(u64::MAX)
                .i32(i32::MIN)
                .f64(f64::from_bits(0x8000_0000_0000_0000))
                .bool(true)
                .bool(false)
                .text("ascii/λ");
        });
    }
    #[test]
    fn count_overflow_is_sticky_without_allocating_or_changing_ordinary_bytes() {
        let mut writer = CanonicalWriter::counting();
        writer.count = Some(u64::MAX);
        writer.u8(1);
        assert_eq!(writer.encoded_len(), None);
        writer.u64(0);
        writer.text("retained");
        assert_eq!(writer.encoded_len(), None);
        assert!(writer.bytes.is_empty());
        assert_eq!(writer.bytes.capacity(), 0);
        let mut ordinary = CanonicalWriter::new();
        ordinary.u8(1).u16(0x0203).text("a");
        assert_eq!(ordinary.body(), &[1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 1, 97]);
    }
}
