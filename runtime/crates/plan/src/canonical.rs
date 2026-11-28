// =============================================================================
// File: canonical.rs
// Description: The one canonical byte encoding this crate hashes, and the domain-separated digest
//              built on top of it.
// Example: CanonicalWriter::new().tag(1).u64(4096).hash(schema("plan-variant-fingerprint", 1)?)
// =============================================================================

use crate::error::{PlanRefusal, PlanResult};
use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

/// Builds a schema identity for a name this crate writes down itself.
///
/// The name is a literal here and always canonical, so the refusal never fires in practice. It is
/// still propagated rather than unwrapped: a crate that unwraps "because it cannot happen" is one
/// edit away from a panic on a path that reads external data.
pub(crate) fn schema(name: &str, version: u32) -> PlanResult<SchemaId> {
    SchemaId::new(name, version).map_err(PlanRefusal::Core)
}

/// A length-prefixed, tag-separated encoder.
///
/// Everything this crate hashes goes through it, so two bodies that differ in any clause differ in
/// their bytes. Variable-length parts carry their length and every variant carries its tag, so no
/// pair of distinct bodies can encode to the same run of bytes by re-reading one field as another.
///
/// It is a second copy of the encoder `tenta-quant` keeps `pub(crate)`, which is a duplication
/// worth naming. What it is *not* is a second copy of a field list: the fields that go into a
/// fingerprint are written once, in [`crate::fingerprint`], and this only turns them into bytes.
#[derive(Clone, Debug, Default)]
pub(crate) struct CanonicalWriter {
    bytes: Vec<u8>,
}

impl CanonicalWriter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn tag(&mut self, tag: u8) -> &mut Self {
        self.bytes.push(tag);
        self
    }

    pub(crate) fn u32(&mut self, value: u32) -> &mut Self {
        self.bytes.extend_from_slice(&value.to_be_bytes());
        self
    }

    pub(crate) fn u64(&mut self, value: u64) -> &mut Self {
        self.bytes.extend_from_slice(&value.to_be_bytes());
        self
    }

    /// A float clause, encoded by its bits rather than by its decimal form: two numbers that print
    /// the same and are not the same number must not hash the same.
    pub(crate) fn f64(&mut self, value: f64) -> &mut Self {
        self.bytes.extend_from_slice(&value.to_bits().to_be_bytes());
        self
    }

    pub(crate) fn bool(&mut self, value: bool) -> &mut Self {
        self.bytes.push(u8::from(value));
        self
    }

    pub(crate) fn text(&mut self, value: &str) -> &mut Self {
        self.u64(value.len() as u64);
        self.bytes.extend_from_slice(value.as_bytes());
        self
    }

    pub(crate) fn digest(&mut self, hash: &ContentHash) -> &mut Self {
        self.text(hash.domain().name());
        self.u32(hash.domain().version());
        self.bytes.extend_from_slice(hash.digest());
        self
    }

    /// The length of a variable-length part, written before its elements.
    pub(crate) fn count(&mut self, len: usize) -> &mut Self {
        self.u64(len as u64);
        self
    }

    #[cfg(test)]
    pub(crate) fn body(&self) -> &[u8] {
        &self.bytes
    }

    /// The domain-separated content hash of what has been written.
    ///
    /// The domain prefix goes into the digest, not only into the type carrying it, so two bodies
    /// of different schemas cannot produce the same thirty-two bytes in the first place. That is
    /// invariant 74's first clause.
    pub(crate) fn hash(&self, domain: SchemaId) -> ContentHash {
        let mut hasher = Sha256::new();
        hasher.update(domain.canonical_prefix());
        hasher.update(&self.bytes);
        let digest: [u8; 32] = hasher.finalize().into();
        ContentHash::new(domain, digest)
    }
}

/// A domain-separated digest of an element type.
///
/// `ElementType` is neither `Ord` nor `Hash` upstream — it names a `QuantSpec` by content hash and
/// carries registry identities — so where it has to be compared as part of a key or folded into an
/// identity it goes through this rather than through a second ordering nobody else would share.
pub(crate) fn element_digest(element: &tenta_quant::ElementType) -> PlanResult<ContentHash> {
    use tenta_quant::ElementType;
    let mut writer = CanonicalWriter::new();
    match element {
        ElementType::Float(float) => {
            writer.tag(1);
            encode_alias(float.id(), &mut writer);
        }
        ElementType::Integer(integer) => {
            writer.tag(2);
            encode_alias(integer.id(), &mut writer);
        }
        ElementType::Quantized(spec) => {
            // `QuantSpecId` exposes no accessor for its content hash, only `Display`, whose output
            // is the domain, the version and the full digest in hexadecimal — fully determined by
            // the value. This is a workaround for a missing accessor, not a shortcut.
            writer.tag(3).text(&spec.to_string());
        }
        ElementType::Boolean => {
            writer.tag(4);
        }
        ElementType::Complex(complex) => {
            writer.tag(5);
            encode_alias(complex.id(), &mut writer);
        }
        ElementType::Custom(custom) => {
            writer.tag(6);
            encode_alias(custom.id(), &mut writer);
        }
    }
    Ok(writer.hash(schema("plan-element-type", 1)?))
}

fn encode_alias(id: &tenta_quant::RegisteredSemanticId, writer: &mut CanonicalWriter) {
    writer.text(id.namespace().as_str());
    writer.text(id.name().as_str());
    writer.u32(id.version().get());
    writer.digest(id.schema_hash());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_length_prefix_separates_two_concatenations() {
        let mut left = CanonicalWriter::new();
        left.text("ab").text("c");
        let mut right = CanonicalWriter::new();
        right.text("a").text("bc");
        assert_ne!(left.body(), right.body());
    }

    #[test]
    fn two_domains_do_not_produce_one_digest() {
        let mut writer = CanonicalWriter::new();
        writer.u64(1);
        let first = writer.hash(schema("plan-a", 1).expect("canonical name"));
        let second = writer.hash(schema("plan-b", 1).expect("canonical name"));
        assert_ne!(first.digest(), second.digest());
        assert!(first.try_equals(&second).is_err());
    }

    #[test]
    fn a_float_is_hashed_by_its_bits() {
        let mut positive = CanonicalWriter::new();
        positive.f64(0.0);
        let mut negative = CanonicalWriter::new();
        negative.f64(-0.0);
        assert_ne!(positive.body(), negative.body());
    }
}
