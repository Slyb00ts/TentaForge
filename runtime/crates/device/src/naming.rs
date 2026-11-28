// =============================================================================
// File: naming.rs
// Description: One canonical name-and-version newtype, generated where a crate-owned reference is
//              needed and the referent belongs to somebody else.
// Example: canonical_ref!(MatrixIsa, "A matrix instruction set an adapter implements.");
// =============================================================================

/// The canonical charset every crate-owned reference name is checked against.
///
/// One function rather than the predicate restated inside each macro: the charset is one normative
/// rule, and two copies of it drift the first time somebody decides an underscore is allowed.
/// `tenta-core-types` states the same rule for capability segments and keeps it private, so this
/// crate cannot call it today; the duplication across the two crates is recorded in
/// `evidence/TF-P02-004/routed-out.md` and belongs to TF-P02-030.
pub(crate) fn is_canonical_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

/// Generates a nominal `name`/`version` reference with a closed charset.
///
/// The charset is closed for the same reason capability names have one: two spellings of a
/// reference would make a lookup answer "no" to something the adapter declared. Every generated
/// type refuses at construction and carries no `Default`.
macro_rules! canonical_ref {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// A name and a version, canonical charset, checked at construction. It is a reference,
        /// not a definition: nothing in this crate interprets what it points at.
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name {
            name: String,
            version: u32,
        }

        impl $name {
            /// Builds the reference, refusing a name outside the canonical charset.
            pub fn new(name: &str, version: u32) -> $crate::error::DeviceResult<Self> {
                if $crate::naming::is_canonical_name(name) {
                    Ok(Self {
                        name: name.to_owned(),
                        version,
                    })
                } else {
                    Err($crate::error::DeviceError::MalformedReferenceName)
                }
            }

            #[must_use]
            pub fn name(&self) -> &str {
                &self.name
            }

            #[must_use]
            pub const fn version(&self) -> u32 {
                self.version
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(formatter, "{}/v{}", self.name, self.version)
            }
        }
    };
}

/// Generates a nominal name with a closed charset and no version.
///
/// Used where the referent has no version of its own — a vendor, a family, a device type — and a
/// version field would be a place to put a number nobody can check.
macro_rules! canonical_name {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Canonical charset, checked at construction, no `Default`.
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(String);

        impl $name {
            /// Builds the name, refusing anything outside the canonical charset.
            pub fn new(name: &str) -> $crate::error::DeviceResult<Self> {
                if $crate::naming::is_canonical_name(name) {
                    Ok(Self(name.to_owned()))
                } else {
                    Err($crate::error::DeviceError::MalformedReferenceName)
                }
            }

            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str(&self.0)
            }
        }
    };
}

pub(crate) use {canonical_name, canonical_ref};

#[cfg(test)]
mod tests {
    use super::is_canonical_name;

    #[test]
    fn one_charset_rule_is_stated_once() {
        assert!(is_canonical_name("native-kfd"));
        assert!(is_canonical_name("gfx1201"));
        assert!(!is_canonical_name(""));
        assert!(!is_canonical_name("Native"));
        assert!(!is_canonical_name("native_kfd"));
        assert!(!is_canonical_name("native kfd"));
    }
}
