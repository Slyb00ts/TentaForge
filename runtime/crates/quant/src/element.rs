// =============================================================================
// File: element.rs
// Description: The element type of a tensor and its resolution against the registry.
// Example: registry.resolve_element(&ElementType::Float(FloatType::new(alias)))?
// =============================================================================

use crate::canonical::{CanonicalWriter, schema};
use crate::descriptor::{NumericCodeDescriptor, NumericStorageDescriptor};
use crate::error::{NumericError, NumericResult};
use crate::quant_spec::{QuantSpec, QuantSpecId};
use crate::registry::{CustomSemantics, NumericRegistry, RegisteredSemanticId};
use tenta_core_types::ContentHash;

macro_rules! alias_type {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// It holds a registry identity, not a variant. The set of formats this can name grows by
        /// registering entries, and never by editing this file.
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name {
            id: RegisteredSemanticId,
        }

        impl $name {
            #[must_use]
            pub const fn new(id: RegisteredSemanticId) -> Self {
                Self { id }
            }

            #[must_use]
            pub const fn id(&self) -> &RegisteredSemanticId {
                &self.id
            }
        }
    };
}

alias_type!(FloatType, "A floating element, named by a registry alias.");
alias_type!(
    IntegerType,
    "An integer element, named by a registry alias."
);
alias_type!(
    ComplexType,
    "A complex element, named by the registry alias of its component format."
);
alias_type!(
    CustomTypeId,
    "A `Custom` element. Legal only when the registry holds a complete registered semantics for \
     it; an opaque identifier that resolves to nothing, or to an entry of another kind, is refused \
     before planning."
);

/// What one element of a tensor is.
///
/// `Quantized` names a `QuantSpec` by its content hash rather than inlining it, so two tensors
/// sharing an encoding share an identity rather than two copies that can drift apart.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ElementType {
    Float(FloatType),
    Integer(IntegerType),
    Quantized(QuantSpecId),
    Boolean,
    Complex(ComplexType),
    Custom(CustomTypeId),
}

/// The canonical digest of an element type.
///
/// One encoding of "which element is this", used by the execution fingerprint and available to
/// every identity that has to fold an element type into a hash. It exists so that there is exactly
/// one such encoding: a second enumeration of the element kinds somewhere downstream is a second
/// place that has to be edited when a kind is added, and the two would then disagree without
/// anything failing.
pub fn element_digest(element: &ElementType) -> NumericResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    encode_element(element, &mut writer);
    Ok(writer.hash(schema("numeric-element-type", 1)?))
}

pub(crate) fn encode_element(element: &ElementType, writer: &mut CanonicalWriter) {
    match element {
        ElementType::Float(float) => {
            writer.tag(1);
            float.id().encode(writer);
        }
        ElementType::Integer(integer) => {
            writer.tag(2);
            integer.id().encode(writer);
        }
        ElementType::Quantized(spec) => {
            writer.tag(3).digest(spec.content_hash());
        }
        ElementType::Boolean => {
            writer.tag(4);
        }
        ElementType::Complex(complex) => {
            writer.tag(5);
            complex.id().encode(writer);
        }
        ElementType::Custom(custom) => {
            writer.tag(6);
            custom.id().encode(writer);
        }
    }
}

/// An element type after the registry has been asked what it means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedElement<'registry> {
    Float(&'registry NumericStorageDescriptor),
    Integer(&'registry NumericStorageDescriptor),
    Quantized(&'registry QuantSpec),
    Boolean,
    Complex {
        component: &'registry NumericStorageDescriptor,
    },
    Custom(&'registry CustomSemantics),
}

impl NumericRegistry {
    /// Resolves an element type, refusing an alias whose entry is of the wrong shape.
    ///
    /// A `Float` naming an entry whose code is an integer is not a float that happens to be stored
    /// oddly; it is a graph that has lost track of what it declared, and it is refused here rather
    /// than surviving into a kernel selection that would read it as either.
    pub fn resolve_element(&self, element: &ElementType) -> NumericResult<ResolvedElement<'_>> {
        match element {
            ElementType::Float(float) => {
                let descriptor = self.resolve_format(float.id())?.descriptor();
                if !descriptor.is_float() {
                    return Err(NumericError::ElementKindMismatch {
                        id: Box::new(float.id().clone()),
                    });
                }
                Ok(ResolvedElement::Float(descriptor))
            }
            ElementType::Integer(integer) => {
                let descriptor = self.resolve_format(integer.id())?.descriptor();
                if *descriptor.code() != NumericCodeDescriptor::Integer {
                    return Err(NumericError::ElementKindMismatch {
                        id: Box::new(integer.id().clone()),
                    });
                }
                Ok(ResolvedElement::Integer(descriptor))
            }
            ElementType::Quantized(id) => {
                Ok(ResolvedElement::Quantized(self.resolve_quant_spec(id)?))
            }
            ElementType::Boolean => Ok(ResolvedElement::Boolean),
            ElementType::Complex(complex) => {
                let descriptor = self.resolve_format(complex.id())?.descriptor();
                if !descriptor.is_float() {
                    return Err(NumericError::ElementKindMismatch {
                        id: Box::new(complex.id().clone()),
                    });
                }
                Ok(ResolvedElement::Complex {
                    component: descriptor,
                })
            }
            ElementType::Custom(custom) => {
                Ok(ResolvedElement::Custom(self.resolve_custom(custom.id())?))
            }
        }
    }
}
