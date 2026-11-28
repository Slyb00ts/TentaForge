// =============================================================================
// File: codebook.rs
// Description: Typed, content-identified literal tables with checked entry-major extents.
// Example: registry.validate_literal_codebook(draft, LiteralCodebookLimits::default())?
// =============================================================================
use crate::canonical::{CanonicalWriter, schema};
use crate::{
    ElementType, LiteralCodebookDefect, NumericError, NumericRegistry, NumericResult, NumericRole,
    NumericRoleSet, RegisteredSemantic, RegisteredSemanticId, RegisteredSemanticRef, SemanticBody,
    SemanticKind, SemanticName, SemanticNamespace, SemanticVersion,
};
use tenta_core_types::ContentHash;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiteralCodebookLimits {
    pub entries: u64,
    pub lanes: u64,
    pub values: u64,
    pub bytes: u64,
}
impl Default for LiteralCodebookLimits {
    fn default() -> Self {
        Self {
            entries: 4096,
            lanes: 8,
            values: 32768,
            bytes: 131072,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiteralCodebookDraft {
    pub element: ElementType,
    pub storage: Option<RegisteredSemanticRef>,
    pub entries: u64,
    pub lanes: u64,
    pub raw_little_endian: Vec<u8>,
    pub roles: NumericRoleSet,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiteralCodebookSemantics {
    draft: Box<LiteralCodebookDraft>,
}
impl LiteralCodebookSemantics {
    pub const fn element(&self) -> &ElementType {
        &self.draft.element
    }
    pub const fn storage(&self) -> Option<&RegisteredSemanticRef> {
        self.draft.storage.as_ref()
    }
    pub const fn entries(&self) -> u64 {
        self.draft.entries
    }
    pub const fn lanes(&self) -> u64 {
        self.draft.lanes
    }
    pub fn raw_little_endian(&self) -> &[u8] {
        &self.draft.raw_little_endian
    }
    pub const fn roles(&self) -> &NumericRoleSet {
        &self.draft.roles
    }
    pub(crate) fn validate_references(&self, registry: &NumericRegistry) -> NumericResult<()> {
        validate_storage(registry, self.element(), self.storage()).map(|_| ())
    }
    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        crate::element::encode_element(self.element(), writer);
        match self.storage() {
            None => {
                writer.u8(0);
            }
            Some(reference) => {
                writer.u8(1);
                reference.id().encode(writer);
                writer.digest(reference.body_hash());
            }
        }
        writer
            .u64(self.entries())
            .u64(self.lanes())
            .u64(self.raw_little_endian().len() as u64);
        for byte in self.raw_little_endian() {
            writer.u8(*byte);
        }
        self.roles().encode(writer);
    }
}
fn refusal(defect: LiteralCodebookDefect) -> NumericError {
    NumericError::LiteralCodebook(defect)
}
fn validate_storage(
    registry: &NumericRegistry,
    element: &ElementType,
    storage: Option<&RegisteredSemanticRef>,
) -> NumericResult<u64> {
    let (_, bits) = crate::scalar::validate_scalar_storage(registry, element, storage)?;
    if let Some(reference) = storage {
        crate::registry::require_standard_scalar(registry, reference)?;
    }
    Ok(u64::from(bits / 8))
}
impl NumericRegistry {
    pub fn validate_literal_codebook(
        &self,
        draft: LiteralCodebookDraft,
        limits: LiteralCodebookLimits,
    ) -> NumericResult<LiteralCodebookSemantics> {
        if draft.entries == 0 || draft.entries > 65536 || draft.entries > limits.entries {
            return Err(refusal(LiteralCodebookDefect::EntryLimit));
        }
        if draft.lanes == 0 || draft.lanes > 8 || draft.lanes > limits.lanes {
            return Err(refusal(LiteralCodebookDefect::LaneLimit));
        }
        let values = draft
            .entries
            .checked_mul(draft.lanes)
            .ok_or(refusal(LiteralCodebookDefect::ArithmeticOverflow))?;
        if values > 524288 || values > limits.values {
            return Err(refusal(LiteralCodebookDefect::ValueLimit));
        }
        let width = validate_storage(self, &draft.element, draft.storage.as_ref())?;
        let bytes = values
            .checked_mul(width)
            .ok_or(refusal(LiteralCodebookDefect::ArithmeticOverflow))?;
        if bytes > 2097152 || bytes > limits.bytes {
            return Err(refusal(LiteralCodebookDefect::ByteLimit));
        }
        if u64::try_from(draft.raw_little_endian.len()).ok() != Some(bytes) {
            return Err(refusal(LiteralCodebookDefect::RawLengthMismatch));
        }
        if draft.roles != NumericRoleSet::new(&[NumericRole::Storage])? {
            return Err(refusal(LiteralCodebookDefect::RoleMismatch));
        }
        Ok(LiteralCodebookSemantics {
            draft: Box::new(draft),
        })
    }
    pub fn resolve_literal_codebook(
        &self,
        reference: &RegisteredSemanticRef,
    ) -> NumericResult<&LiteralCodebookSemantics> {
        let entry = self.resolve_ref(reference)?;
        let book = match entry.body() {
            SemanticBody::LiteralCodebook(book) => book,
            body => {
                return Err(NumericError::SemanticKindMismatch {
                    id: Box::new(reference.id().clone()),
                    expected: SemanticKind::LiteralCodebook,
                    found: body.kind(),
                });
            }
        };
        let expected = literal_codebook_schema_hash()?;
        if reference.id().schema_hash() != &expected {
            return Err(NumericError::SemanticHashConflict {
                id: Box::new(reference.id().clone()),
                registered: Box::new(expected),
            });
        }
        book.validate_references(self)?;
        Ok(book)
    }
}
/// **An OCP E4M3 (`E4M3FN`) code as the binary32 word of its value** (OCP Microscaling Formats
/// v1.0, section 5.3.3; ADR-0012 amendment of 2026-10-07): sign, four exponent bits biased by 7,
/// three mantissa bits; exponent zero is `m · 2^-9`, otherwise `(8 + m) · 2^(e - 10)`; no
/// infinity, and `S.1111.111` is NaN, kept with its sign as the quiet NaN. Every value is exact
/// in binary32.
fn ocp_e4m3(code: u8) -> u32 {
    let sign = u32::from(code >> 7) << 31;
    let exponent = i32::from((code >> 3) & 15);
    let mantissa = u32::from(code & 7);
    if exponent == 15 && mantissa == 7 {
        return sign | 0x7fc0_0000;
    }
    let (significand, power) = if exponent == 0 {
        (mantissa, -9)
    } else {
        (8 + mantissa, exponent - 10)
    };
    if significand == 0 {
        return sign;
    }
    // `significand · 2^power` with 1 ≤ significand ≤ 15: a normal binary32 whose exponent is the
    // position of the leading bit.
    let leading = 31 - significand.leading_zeros();
    let biased = (127 + power + leading as i32) as u32;
    sign | (biased << 23) | ((significand << (23 - leading)) & 0x007f_ffff)
}

/// **An OCP E8M0 scale code as the binary32 word of its value**: `2^(x - 127)` for 0 to 254 —
/// `2^-127` is the binary32 subnormal `0x0040_0000`, every other one the normal word `x << 23` —
/// and NaN for 255.
fn ocp_e8m0(code: u8) -> u32 {
    match code {
        0 => 0x0040_0000,
        255 => 0x7fc0_0000,
        _ => u32::from(code) << 23,
    }
}

pub fn literal_codebook_schema_hash() -> NumericResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text("literal-codebook-semantics").u32(1);
    Ok(writer.hash(schema("numeric-literal-codebook-schema", 1)?))
}
pub(crate) fn initial_literal_codebook(
    registry: &NumericRegistry,
    name: &str,
) -> NumericResult<RegisteredSemantic> {
    let generated: Vec<u8>;
    let (scalar, raw): (&str, &[u8]) = match name {
        "ggml-iq4-literal-codebook" => (
            "int8",
            &[
                129, 152, 173, 191, 207, 221, 234, 246, 1, 13, 25, 38, 53, 69, 89, 113,
            ],
        ),
        "ggml-q1-literal-codebook" => ("int8", &[255, 1]),
        "ggml-fp4-literal-codebook" => (
            "int8",
            &[
                0, 1, 2, 3, 4, 6, 8, 12, 0, 255, 254, 253, 252, 250, 248, 244,
            ],
        ),
        "ggml-mxfp4-scale-codebook" => (
            "fp32",
            &[
                0, 0, 32, 0, 0, 0, 64, 0, 0, 0, 128, 0, 0, 0, 0, 1, 0, 0, 128, 1, 0, 0, 0, 2, 0, 0,
                128, 2, 0, 0, 0, 3, 0, 0, 128, 3, 0, 0, 0, 4, 0, 0, 128, 4, 0, 0, 0, 5, 0, 0, 128,
                5, 0, 0, 0, 6, 0, 0, 128, 6, 0, 0, 0, 7, 0, 0, 128, 7, 0, 0, 0, 8, 0, 0, 128, 8, 0,
                0, 0, 9, 0, 0, 128, 9, 0, 0, 0, 10, 0, 0, 128, 10, 0, 0, 0, 11, 0, 0, 128, 11, 0,
                0, 0, 12, 0, 0, 128, 12, 0, 0, 0, 13, 0, 0, 128, 13, 0, 0, 0, 14, 0, 0, 128, 14, 0,
                0, 0, 15, 0, 0, 128, 15, 0, 0, 0, 16, 0, 0, 128, 16, 0, 0, 0, 17, 0, 0, 128, 17, 0,
                0, 0, 18, 0, 0, 128, 18, 0, 0, 0, 19, 0, 0, 128, 19, 0, 0, 0, 20, 0, 0, 128, 20, 0,
                0, 0, 21, 0, 0, 128, 21, 0, 0, 0, 22, 0, 0, 128, 22, 0, 0, 0, 23, 0, 0, 128, 23, 0,
                0, 0, 24, 0, 0, 128, 24, 0, 0, 0, 25, 0, 0, 128, 25, 0, 0, 0, 26, 0, 0, 128, 26, 0,
                0, 0, 27, 0, 0, 128, 27, 0, 0, 0, 28, 0, 0, 128, 28, 0, 0, 0, 29, 0, 0, 128, 29, 0,
                0, 0, 30, 0, 0, 128, 30, 0, 0, 0, 31, 0, 0, 128, 31, 0, 0, 0, 32, 0, 0, 128, 32, 0,
                0, 0, 33, 0, 0, 128, 33, 0, 0, 0, 34, 0, 0, 128, 34, 0, 0, 0, 35, 0, 0, 128, 35, 0,
                0, 0, 36, 0, 0, 128, 36, 0, 0, 0, 37, 0, 0, 128, 37, 0, 0, 0, 38, 0, 0, 128, 38, 0,
                0, 0, 39, 0, 0, 128, 39, 0, 0, 0, 40, 0, 0, 128, 40, 0, 0, 0, 41, 0, 0, 128, 41, 0,
                0, 0, 42, 0, 0, 128, 42, 0, 0, 0, 43, 0, 0, 128, 43, 0, 0, 0, 44, 0, 0, 128, 44, 0,
                0, 0, 45, 0, 0, 128, 45, 0, 0, 0, 46, 0, 0, 128, 46, 0, 0, 0, 47, 0, 0, 128, 47, 0,
                0, 0, 48, 0, 0, 128, 48, 0, 0, 0, 49, 0, 0, 128, 49, 0, 0, 0, 50, 0, 0, 128, 50, 0,
                0, 0, 51, 0, 0, 128, 51, 0, 0, 0, 52, 0, 0, 128, 52, 0, 0, 0, 53, 0, 0, 128, 53, 0,
                0, 0, 54, 0, 0, 128, 54, 0, 0, 0, 55, 0, 0, 128, 55, 0, 0, 0, 56, 0, 0, 128, 56, 0,
                0, 0, 57, 0, 0, 128, 57, 0, 0, 0, 58, 0, 0, 128, 58, 0, 0, 0, 59, 0, 0, 128, 59, 0,
                0, 0, 60, 0, 0, 128, 60, 0, 0, 0, 61, 0, 0, 128, 61, 0, 0, 0, 62, 0, 0, 128, 62, 0,
                0, 0, 63, 0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 128, 64, 0, 0, 0, 65, 0, 0, 128, 65, 0,
                0, 0, 66, 0, 0, 128, 66, 0, 0, 0, 67, 0, 0, 128, 67, 0, 0, 0, 68, 0, 0, 128, 68, 0,
                0, 0, 69, 0, 0, 128, 69, 0, 0, 0, 70, 0, 0, 128, 70, 0, 0, 0, 71, 0, 0, 128, 71, 0,
                0, 0, 72, 0, 0, 128, 72, 0, 0, 0, 73, 0, 0, 128, 73, 0, 0, 0, 74, 0, 0, 128, 74, 0,
                0, 0, 75, 0, 0, 128, 75, 0, 0, 0, 76, 0, 0, 128, 76, 0, 0, 0, 77, 0, 0, 128, 77, 0,
                0, 0, 78, 0, 0, 128, 78, 0, 0, 0, 79, 0, 0, 128, 79, 0, 0, 0, 80, 0, 0, 128, 80, 0,
                0, 0, 81, 0, 0, 128, 81, 0, 0, 0, 82, 0, 0, 128, 82, 0, 0, 0, 83, 0, 0, 128, 83, 0,
                0, 0, 84, 0, 0, 128, 84, 0, 0, 0, 85, 0, 0, 128, 85, 0, 0, 0, 86, 0, 0, 128, 86, 0,
                0, 0, 87, 0, 0, 128, 87, 0, 0, 0, 88, 0, 0, 128, 88, 0, 0, 0, 89, 0, 0, 128, 89, 0,
                0, 0, 90, 0, 0, 128, 90, 0, 0, 0, 91, 0, 0, 128, 91, 0, 0, 0, 92, 0, 0, 128, 92, 0,
                0, 0, 93, 0, 0, 128, 93, 0, 0, 0, 94, 0, 0, 128, 94, 0, 0, 0, 95, 0, 0, 128, 95, 0,
                0, 0, 96, 0, 0, 128, 96, 0, 0, 0, 97, 0, 0, 128, 97, 0, 0, 0, 98, 0, 0, 128, 98, 0,
                0, 0, 99, 0, 0, 128, 99, 0, 0, 0, 100, 0, 0, 128, 100, 0, 0, 0, 101, 0, 0, 128,
                101, 0, 0, 0, 102, 0, 0, 128, 102, 0, 0, 0, 103, 0, 0, 128, 103, 0, 0, 0, 104, 0,
                0, 128, 104, 0, 0, 0, 105, 0, 0, 128, 105, 0, 0, 0, 106, 0, 0, 128, 106, 0, 0, 0,
                107, 0, 0, 128, 107, 0, 0, 0, 108, 0, 0, 128, 108, 0, 0, 0, 109, 0, 0, 128, 109, 0,
                0, 0, 110, 0, 0, 128, 110, 0, 0, 0, 111, 0, 0, 128, 111, 0, 0, 0, 112, 0, 0, 128,
                112, 0, 0, 0, 113, 0, 0, 128, 113, 0, 0, 0, 114, 0, 0, 128, 114, 0, 0, 0, 115, 0,
                0, 128, 115, 0, 0, 0, 116, 0, 0, 128, 116, 0, 0, 0, 117, 0, 0, 128, 117, 0, 0, 0,
                118, 0, 0, 128, 118, 0, 0, 0, 119, 0, 0, 128, 119, 0, 0, 0, 120, 0, 0, 128, 120, 0,
                0, 0, 121, 0, 0, 128, 121, 0, 0, 0, 122, 0, 0, 128, 122, 0, 0, 0, 123, 0, 0, 128,
                123, 0, 0, 0, 124, 0, 0, 128, 124, 0, 0, 0, 125, 0, 0, 128, 125, 0, 0, 0, 126, 0,
                0, 128, 126, 0, 0, 0, 127,
            ],
        ),
        "ggml-nvfp4-scale-codebook" => (
            "fp32",
            &[
                0, 0, 0, 0, 0, 0, 128, 58, 0, 0, 0, 59, 0, 0, 64, 59, 0, 0, 128, 59, 0, 0, 160, 59,
                0, 0, 192, 59, 0, 0, 224, 59, 0, 0, 0, 60, 0, 0, 16, 60, 0, 0, 32, 60, 0, 0, 48,
                60, 0, 0, 64, 60, 0, 0, 80, 60, 0, 0, 96, 60, 0, 0, 112, 60, 0, 0, 128, 60, 0, 0,
                144, 60, 0, 0, 160, 60, 0, 0, 176, 60, 0, 0, 192, 60, 0, 0, 208, 60, 0, 0, 224, 60,
                0, 0, 240, 60, 0, 0, 0, 61, 0, 0, 16, 61, 0, 0, 32, 61, 0, 0, 48, 61, 0, 0, 64, 61,
                0, 0, 80, 61, 0, 0, 96, 61, 0, 0, 112, 61, 0, 0, 128, 61, 0, 0, 144, 61, 0, 0, 160,
                61, 0, 0, 176, 61, 0, 0, 192, 61, 0, 0, 208, 61, 0, 0, 224, 61, 0, 0, 240, 61, 0,
                0, 0, 62, 0, 0, 16, 62, 0, 0, 32, 62, 0, 0, 48, 62, 0, 0, 64, 62, 0, 0, 80, 62, 0,
                0, 96, 62, 0, 0, 112, 62, 0, 0, 128, 62, 0, 0, 144, 62, 0, 0, 160, 62, 0, 0, 176,
                62, 0, 0, 192, 62, 0, 0, 208, 62, 0, 0, 224, 62, 0, 0, 240, 62, 0, 0, 0, 63, 0, 0,
                16, 63, 0, 0, 32, 63, 0, 0, 48, 63, 0, 0, 64, 63, 0, 0, 80, 63, 0, 0, 96, 63, 0, 0,
                112, 63, 0, 0, 128, 63, 0, 0, 144, 63, 0, 0, 160, 63, 0, 0, 176, 63, 0, 0, 192, 63,
                0, 0, 208, 63, 0, 0, 224, 63, 0, 0, 240, 63, 0, 0, 0, 64, 0, 0, 16, 64, 0, 0, 32,
                64, 0, 0, 48, 64, 0, 0, 64, 64, 0, 0, 80, 64, 0, 0, 96, 64, 0, 0, 112, 64, 0, 0,
                128, 64, 0, 0, 144, 64, 0, 0, 160, 64, 0, 0, 176, 64, 0, 0, 192, 64, 0, 0, 208, 64,
                0, 0, 224, 64, 0, 0, 240, 64, 0, 0, 0, 65, 0, 0, 16, 65, 0, 0, 32, 65, 0, 0, 48,
                65, 0, 0, 64, 65, 0, 0, 80, 65, 0, 0, 96, 65, 0, 0, 112, 65, 0, 0, 128, 65, 0, 0,
                144, 65, 0, 0, 160, 65, 0, 0, 176, 65, 0, 0, 192, 65, 0, 0, 208, 65, 0, 0, 224, 65,
                0, 0, 240, 65, 0, 0, 0, 66, 0, 0, 16, 66, 0, 0, 32, 66, 0, 0, 48, 66, 0, 0, 64, 66,
                0, 0, 80, 66, 0, 0, 96, 66, 0, 0, 112, 66, 0, 0, 128, 66, 0, 0, 144, 66, 0, 0, 160,
                66, 0, 0, 176, 66, 0, 0, 192, 66, 0, 0, 208, 66, 0, 0, 224, 66, 0, 0, 240, 66, 0,
                0, 0, 67, 0, 0, 16, 67, 0, 0, 32, 67, 0, 0, 48, 67, 0, 0, 64, 67, 0, 0, 80, 67, 0,
                0, 96, 67, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 58, 0, 0, 0, 59, 0, 0, 64, 59, 0, 0,
                128, 59, 0, 0, 160, 59, 0, 0, 192, 59, 0, 0, 224, 59, 0, 0, 0, 60, 0, 0, 16, 60, 0,
                0, 32, 60, 0, 0, 48, 60, 0, 0, 64, 60, 0, 0, 80, 60, 0, 0, 96, 60, 0, 0, 112, 60,
                0, 0, 128, 60, 0, 0, 144, 60, 0, 0, 160, 60, 0, 0, 176, 60, 0, 0, 192, 60, 0, 0,
                208, 60, 0, 0, 224, 60, 0, 0, 240, 60, 0, 0, 0, 61, 0, 0, 16, 61, 0, 0, 32, 61, 0,
                0, 48, 61, 0, 0, 64, 61, 0, 0, 80, 61, 0, 0, 96, 61, 0, 0, 112, 61, 0, 0, 128, 61,
                0, 0, 144, 61, 0, 0, 160, 61, 0, 0, 176, 61, 0, 0, 192, 61, 0, 0, 208, 61, 0, 0,
                224, 61, 0, 0, 240, 61, 0, 0, 0, 62, 0, 0, 16, 62, 0, 0, 32, 62, 0, 0, 48, 62, 0,
                0, 64, 62, 0, 0, 80, 62, 0, 0, 96, 62, 0, 0, 112, 62, 0, 0, 128, 62, 0, 0, 144, 62,
                0, 0, 160, 62, 0, 0, 176, 62, 0, 0, 192, 62, 0, 0, 208, 62, 0, 0, 224, 62, 0, 0,
                240, 62, 0, 0, 0, 63, 0, 0, 16, 63, 0, 0, 32, 63, 0, 0, 48, 63, 0, 0, 64, 63, 0, 0,
                80, 63, 0, 0, 96, 63, 0, 0, 112, 63, 0, 0, 128, 63, 0, 0, 144, 63, 0, 0, 160, 63,
                0, 0, 176, 63, 0, 0, 192, 63, 0, 0, 208, 63, 0, 0, 224, 63, 0, 0, 240, 63, 0, 0, 0,
                64, 0, 0, 16, 64, 0, 0, 32, 64, 0, 0, 48, 64, 0, 0, 64, 64, 0, 0, 80, 64, 0, 0, 96,
                64, 0, 0, 112, 64, 0, 0, 128, 64, 0, 0, 144, 64, 0, 0, 160, 64, 0, 0, 176, 64, 0,
                0, 192, 64, 0, 0, 208, 64, 0, 0, 224, 64, 0, 0, 240, 64, 0, 0, 0, 65, 0, 0, 16, 65,
                0, 0, 32, 65, 0, 0, 48, 65, 0, 0, 64, 65, 0, 0, 80, 65, 0, 0, 96, 65, 0, 0, 112,
                65, 0, 0, 128, 65, 0, 0, 144, 65, 0, 0, 160, 65, 0, 0, 176, 65, 0, 0, 192, 65, 0,
                0, 208, 65, 0, 0, 224, 65, 0, 0, 240, 65, 0, 0, 0, 66, 0, 0, 16, 66, 0, 0, 32, 66,
                0, 0, 48, 66, 0, 0, 64, 66, 0, 0, 80, 66, 0, 0, 96, 66, 0, 0, 112, 66, 0, 0, 128,
                66, 0, 0, 144, 66, 0, 0, 160, 66, 0, 0, 176, 66, 0, 0, 192, 66, 0, 0, 208, 66, 0,
                0, 224, 66, 0, 0, 240, 66, 0, 0, 0, 67, 0, 0, 16, 67, 0, 0, 32, 67, 0, 0, 48, 67,
                0, 0, 64, 67, 0, 0, 80, 67, 0, 0, 96, 67, 0, 0, 112, 67,
            ],
        ),
        "ocp-e4m3-literal-codebook" => {
            generated = (0..=255_u8).flat_map(|code| ocp_e4m3(code).to_le_bytes()).collect();
            ("fp32", &generated)
        }
        "ocp-e8m0-scale-codebook" => {
            generated = (0..=255_u8).flat_map(|code| ocp_e8m0(code).to_le_bytes()).collect();
            ("fp32", &generated)
        }
        _ => {
            return Err(NumericError::BlockProfile(
                crate::BlockProfileDefect::ReferenceAssociation,
            ));
        }
    };
    let id = crate::standard_alias(registry, scalar)?.clone();
    let storage = RegisteredSemanticRef::of(registry.resolve(&id)?)?;
    let width = if scalar == "fp32" { 4 } else { 1 };
    let limits = LiteralCodebookLimits::default();
    let entries = (raw.len() / width) as u64;
    if entries == 0 || entries > limits.entries {
        return Err(refusal(LiteralCodebookDefect::EntryLimit));
    }
    if limits.lanes == 0 {
        return Err(refusal(LiteralCodebookDefect::LaneLimit));
    }
    if entries > limits.values {
        return Err(refusal(LiteralCodebookDefect::ValueLimit));
    }
    if raw.len() as u64 > limits.bytes {
        return Err(refusal(LiteralCodebookDefect::ByteLimit));
    }
    let body = registry.validate_literal_codebook(
        LiteralCodebookDraft {
            element: if scalar == "fp32" {
                ElementType::Float(crate::FloatType::new(id))
            } else {
                ElementType::Integer(crate::IntegerType::new(id))
            },
            storage: Some(storage),
            entries,
            lanes: 1,
            raw_little_endian: raw.to_vec(),
            roles: NumericRoleSet::new(&[NumericRole::Storage])?,
        },
        LiteralCodebookLimits::default(),
    )?;
    Ok(RegisteredSemantic::new(
        RegisteredSemanticId::new(
            SemanticNamespace::new("numeric")?,
            SemanticName::new(name)?,
            SemanticVersion::new(1),
            literal_codebook_schema_hash()?,
        ),
        SemanticBody::LiteralCodebook(body),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ComplexType, FloatType, IntegerType, standard_alias};
    fn draft(
        registry: &NumericRegistry,
        name: Option<&str>,
        kind: u8,
        entries: u64,
        lanes: u64,
        bytes: Vec<u8>,
    ) -> LiteralCodebookDraft {
        let (element, storage) = if let Some(name) = name {
            let id = standard_alias(registry, name).expect("scalar ID");
            let storage = RegisteredSemanticRef::of(registry.resolve(&id).expect("scalar body"))
                .expect("full reference");
            let element = match kind {
                0 => ElementType::Integer(IntegerType::new(id)),
                1 => ElementType::Float(FloatType::new(id)),
                _ => ElementType::Complex(ComplexType::new(id)),
            };
            (element, Some(storage))
        } else {
            (ElementType::Boolean, None)
        };
        LiteralCodebookDraft {
            element,
            storage,
            entries,
            lanes,
            raw_little_endian: bytes,
            roles: NumericRoleSet::new(&[NumericRole::Storage]).expect("storage"),
        }
    }
    #[test]
    fn all_fourteen_typed_literals_preserve_raw_entry_lane_bytes() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let value = draft(&registry, None, 0, 1, 1, vec![2]);
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(&registry, Some("int8"), 0, 1, 1, vec![128]);
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(&registry, Some("int16"), 0, 1, 1, vec![0, 128]);
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(&registry, Some("int32"), 0, 1, 1, vec![0, 0, 0, 128]);
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(
            &registry,
            Some("int64"),
            0,
            1,
            1,
            vec![0, 0, 0, 0, 0, 0, 0, 128],
        );
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(&registry, Some("uint8"), 0, 1, 1, vec![255]);
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(&registry, Some("uint16"), 0, 1, 1, vec![255, 255]);
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(&registry, Some("uint32"), 0, 1, 1, vec![255, 255, 255, 255]);
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(
            &registry,
            Some("uint64"),
            0,
            1,
            1,
            vec![255, 255, 255, 255, 255, 255, 255, 255],
        );
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(&registry, Some("fp16"), 1, 1, 1, vec![1, 128]);
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(&registry, Some("bf16"), 1, 1, 1, vec![1, 128]);
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(&registry, Some("fp32"), 1, 1, 1, vec![1, 0, 128, 127]);
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(
            &registry,
            Some("fp64"),
            1,
            1,
            1,
            vec![1, 0, 0, 0, 0, 0, 240, 127],
        );
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(
            &registry,
            Some("fp32"),
            2,
            1,
            1,
            vec![0, 0, 0, 128, 1, 0, 192, 127],
        );
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
        let value = draft(
            &registry,
            Some("fp32"),
            2,
            2,
            2,
            vec![
                0, 0, 128, 63, 0, 0, 0, 128, 0, 0, 0, 64, 1, 0, 192, 127, 0, 0, 64, 64, 0, 0, 128,
                64, 0, 0, 160, 64, 0, 0, 192, 64,
            ],
        );
        let expected = value.raw_little_endian.clone();
        let table = registry
            .validate_literal_codebook(value, LiteralCodebookLimits::default())
            .expect("typed literal");
        assert_eq!(table.raw_little_endian(), expected);
    }
    #[test]
    fn exact_typed_hard_byte_boundary_and_preflight_caps() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let limits = LiteralCodebookLimits {
            entries: 65536,
            lanes: 8,
            values: 524288,
            bytes: 2097152,
        };
        let value = draft(&registry, Some("fp32"), 2, 65536, 4, vec![0; 2097152]);
        assert_eq!(
            registry
                .validate_literal_codebook(value, limits)
                .expect("exact byte bound")
                .raw_little_endian()
                .len(),
            2097152
        );
        let value = draft(&registry, Some("fp32"), 2, 65536, 5, vec![0; 2621440]);
        assert_eq!(
            registry.validate_literal_codebook(value, limits),
            Err(refusal(LiteralCodebookDefect::ByteLimit))
        );
        let value = draft(&registry, Some("fp32"), 2, 65536, 4, vec![0; 2097153]);
        assert_eq!(
            registry.validate_literal_codebook(value, limits),
            Err(refusal(LiteralCodebookDefect::RawLengthMismatch))
        );
        for (limits, defect) in [
            (
                LiteralCodebookLimits {
                    entries: 0,
                    ..limits
                },
                LiteralCodebookDefect::EntryLimit,
            ),
            (
                LiteralCodebookLimits { lanes: 0, ..limits },
                LiteralCodebookDefect::LaneLimit,
            ),
            (
                LiteralCodebookLimits {
                    values: 0,
                    ..limits
                },
                LiteralCodebookDefect::ValueLimit,
            ),
            (
                LiteralCodebookLimits { bytes: 0, ..limits },
                LiteralCodebookDefect::ByteLimit,
            ),
        ] {
            let value = draft(&registry, Some("int8"), 0, 1, 1, vec![127]);
            assert_eq!(
                registry.validate_literal_codebook(value, limits),
                Err(refusal(defect))
            );
        }
        let value = draft(&registry, Some("int8"), 0, u64::MAX, 8, Vec::new());
        assert_eq!(
            registry.validate_literal_codebook(value, limits),
            Err(refusal(LiteralCodebookDefect::EntryLimit))
        );
    }
    #[test]
    fn full_standard_scalar_reference_and_role_are_mandatory() {
        let mut registry = NumericRegistry::with_standard_formats().expect("registry");
        let mut value = draft(&registry, Some("int8"), 0, 1, 1, vec![127]);
        let reference = value.storage.clone().expect("original reference");
        let original = registry.resolve_format(reference.id()).expect("scalar");
        let descriptor = original.descriptor().clone();
        let changed = RegisteredSemantic::new(
            reference.id().clone(),
            SemanticBody::NumericFormat(crate::NumericFormat::new(
                descriptor,
                NumericRoleSet::new(&[NumericRole::Storage]).expect("changed roles"),
            )),
        );
        value.storage = Some(RegisteredSemanticRef::of(&changed).expect("changed reference"));
        assert!(matches!(
            registry.validate_literal_codebook(value.clone(), LiteralCodebookLimits::default()),
            Err(NumericError::SemanticBodyConflict { .. })
        ));
        let mut foreign = NumericRegistry::new();
        foreign.register(changed).expect("foreign changed scalar");
        assert!(matches!(
            foreign.validate_literal_codebook(value, LiteralCodebookLimits::default()),
            Err(NumericError::ScalarDecode(
                crate::ScalarDecodeDefect::InvalidReferenceAssociation
            ))
        ));
        let mut value = draft(&registry, Some("int8"), 0, 1, 1, vec![127]);
        value.storage = None;
        assert!(matches!(
            registry.validate_literal_codebook(value, LiteralCodebookLimits::default()),
            Err(NumericError::ScalarDecode(
                crate::ScalarDecodeDefect::InvalidReferenceAssociation
            ))
        ));
        let mut value = draft(&registry, None, 0, 1, 1, vec![2]);
        value.storage = Some(reference);
        assert!(matches!(
            registry.validate_literal_codebook(value, LiteralCodebookLimits::default()),
            Err(NumericError::ScalarDecode(
                crate::ScalarDecodeDefect::InvalidReferenceAssociation
            ))
        ));
        let mut value = draft(&registry, None, 0, 1, 1, vec![2]);
        value.roles = NumericRoleSet::new(&[NumericRole::Compute]).expect("compute");
        assert_eq!(
            registry.validate_literal_codebook(value, LiteralCodebookLimits::default()),
            Err(refusal(LiteralCodebookDefect::RoleMismatch))
        );
        let body = registry
            .validate_literal_codebook(
                draft(&registry, Some("int8"), 0, 1, 1, vec![127]),
                LiteralCodebookLimits::default(),
            )
            .expect("body");
        let bad = RegisteredSemantic::new(
            RegisteredSemanticId::new(
                SemanticNamespace::new("numeric").expect("namespace"),
                SemanticName::new("wrong-schema-book").expect("name"),
                SemanticVersion::new(1),
                crate::format_schema_hash().expect("wrong schema"),
            ),
            SemanticBody::LiteralCodebook(body),
        );
        assert!(matches!(
            registry.register(bad),
            Err(NumericError::SemanticHashConflict { .. })
        ));
    }
    #[test]
    fn original_thirty_two_and_new_three_complete_body_goldens() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let id = standard_alias(&registry, "fp64").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                90, 65, 55, 154, 36, 17, 192, 217, 173, 214, 156, 166, 161, 164, 130, 231, 29, 184,
                162, 14, 25, 117, 239, 188, 101, 115, 252, 85, 180, 227, 241, 31
            ]
        );
        let id = standard_alias(&registry, "fp32").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                40, 28, 156, 64, 44, 104, 240, 7, 147, 16, 147, 33, 100, 140, 123, 127, 203, 108,
                12, 214, 232, 213, 154, 234, 9, 243, 143, 208, 30, 115, 59, 47
            ]
        );
        let id = standard_alias(&registry, "fp16").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                171, 72, 154, 164, 216, 245, 217, 4, 144, 45, 202, 28, 48, 13, 205, 236, 128, 19,
                225, 7, 180, 184, 154, 165, 11, 206, 151, 180, 164, 87, 86, 239
            ]
        );
        let id = standard_alias(&registry, "bf16").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                147, 138, 250, 216, 169, 82, 248, 140, 33, 164, 243, 108, 118, 150, 44, 75, 142,
                83, 208, 78, 194, 164, 144, 232, 218, 90, 29, 99, 115, 63, 232, 7
            ]
        );
        let id = standard_alias(&registry, "fp8-e4m3").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                64, 213, 168, 72, 205, 247, 83, 14, 224, 211, 57, 219, 148, 227, 49, 232, 189, 105,
                169, 11, 133, 121, 247, 57, 128, 6, 100, 28, 222, 102, 155, 175
            ]
        );
        let id = standard_alias(&registry, "fp8-e5m2").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                2, 8, 106, 1, 229, 215, 129, 126, 154, 216, 81, 247, 114, 245, 191, 25, 85, 147,
                121, 48, 55, 125, 122, 90, 235, 139, 252, 171, 48, 254, 122, 33
            ]
        );
        let id = standard_alias(&registry, "fp4-e2m1").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                41, 240, 217, 69, 146, 122, 33, 34, 91, 59, 247, 144, 124, 190, 13, 238, 161, 105,
                80, 49, 131, 151, 144, 144, 29, 90, 51, 171, 5, 198, 83, 219
            ]
        );
        let id = standard_alias(&registry, "tf32").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                113, 181, 130, 135, 169, 18, 157, 208, 236, 181, 40, 20, 82, 2, 98, 141, 74, 74,
                182, 176, 246, 29, 24, 70, 165, 196, 161, 167, 27, 195, 41, 122
            ]
        );
        let id = standard_alias(&registry, "int32").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                6, 229, 137, 181, 244, 5, 163, 124, 220, 223, 220, 171, 169, 245, 122, 93, 242,
                219, 166, 3, 82, 224, 128, 207, 53, 5, 91, 4, 67, 89, 32, 12
            ]
        );
        let id = standard_alias(&registry, "int8").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                126, 54, 244, 25, 129, 122, 222, 164, 87, 158, 144, 28, 243, 49, 161, 30, 144, 135,
                78, 61, 37, 190, 142, 241, 69, 193, 191, 133, 204, 118, 45, 112
            ]
        );
        let id = standard_alias(&registry, "int4").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                42, 154, 11, 236, 118, 138, 72, 72, 134, 244, 22, 215, 104, 250, 233, 96, 230, 169,
                164, 120, 163, 217, 174, 125, 215, 97, 219, 1, 92, 245, 94, 110
            ]
        );
        let id = standard_alias(&registry, "int3").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                201, 206, 127, 64, 82, 74, 124, 235, 147, 90, 99, 133, 246, 47, 120, 85, 9, 199,
                24, 90, 197, 198, 139, 26, 10, 31, 151, 18, 71, 134, 14, 234
            ]
        );
        let id = standard_alias(&registry, "int2").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                231, 190, 162, 13, 6, 29, 29, 250, 179, 69, 197, 63, 31, 14, 220, 19, 5, 79, 161,
                68, 129, 244, 105, 114, 23, 182, 146, 120, 150, 87, 206, 245
            ]
        );
        let id = standard_alias(&registry, "nf4").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                237, 140, 125, 168, 72, 112, 178, 246, 38, 212, 100, 85, 35, 107, 152, 110, 64,
                118, 216, 196, 40, 109, 143, 207, 51, 97, 244, 83, 246, 208, 73, 45
            ]
        );
        let id = standard_alias(&registry, "nvfp4").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                201, 140, 81, 241, 59, 132, 1, 229, 248, 38, 8, 191, 192, 228, 84, 11, 63, 2, 139,
                82, 191, 14, 7, 74, 254, 197, 53, 198, 119, 54, 234, 11
            ]
        );
        let id = standard_alias(&registry, "mxfp4").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                48, 180, 64, 180, 84, 170, 108, 104, 65, 238, 38, 13, 172, 184, 41, 8, 255, 142,
                135, 13, 252, 41, 9, 71, 220, 116, 20, 225, 52, 206, 114, 214
            ]
        );
        let id = standard_alias(&registry, "int16").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                193, 229, 3, 59, 144, 123, 181, 11, 64, 13, 101, 127, 25, 126, 23, 254, 17, 85,
                215, 243, 158, 167, 253, 233, 237, 154, 168, 36, 214, 115, 83, 185
            ]
        );
        let id = standard_alias(&registry, "int64").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                7, 186, 20, 166, 111, 92, 180, 125, 124, 110, 60, 253, 226, 47, 97, 171, 173, 241,
                124, 74, 231, 153, 250, 245, 9, 100, 90, 198, 166, 102, 6, 249
            ]
        );
        let id = standard_alias(&registry, "uint8").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                233, 17, 177, 248, 43, 70, 199, 199, 134, 192, 130, 209, 52, 175, 39, 202, 247,
                175, 255, 121, 95, 31, 59, 25, 224, 137, 145, 40, 239, 100, 108, 173
            ]
        );
        let id = standard_alias(&registry, "uint16").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                198, 166, 192, 4, 200, 231, 53, 252, 112, 215, 145, 134, 137, 101, 217, 112, 178,
                36, 35, 36, 51, 76, 101, 198, 223, 140, 203, 79, 45, 19, 100, 177
            ]
        );
        let id = standard_alias(&registry, "uint32").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                75, 59, 47, 49, 109, 171, 149, 150, 90, 113, 55, 156, 235, 63, 237, 190, 116, 184,
                75, 253, 28, 150, 116, 165, 233, 136, 138, 215, 226, 59, 196, 208
            ]
        );
        let id = standard_alias(&registry, "uint64").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                117, 237, 8, 70, 34, 42, 85, 234, 14, 95, 69, 43, 198, 153, 197, 191, 8, 175, 115,
                239, 142, 122, 215, 36, 177, 8, 244, 44, 83, 250, 110, 160
            ]
        );
        let id = standard_alias(&registry, "gguf-q4-0").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                196, 175, 32, 0, 197, 158, 47, 88, 76, 140, 109, 118, 171, 63, 99, 244, 66, 73,
                122, 85, 83, 96, 70, 223, 190, 85, 185, 120, 71, 70, 103, 233
            ]
        );
        let id = standard_alias(&registry, "gguf-q5-0").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                77, 200, 44, 244, 100, 73, 189, 178, 217, 248, 26, 219, 232, 85, 153, 216, 134,
                237, 43, 248, 101, 247, 195, 180, 148, 17, 159, 137, 251, 177, 195, 176
            ]
        );
        let id = standard_alias(&registry, "gguf-q8-0").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                197, 80, 246, 171, 124, 36, 68, 50, 255, 28, 129, 218, 31, 27, 163, 117, 191, 93,
                248, 207, 70, 59, 254, 85, 182, 94, 245, 32, 160, 226, 124, 144
            ]
        );
        let id = standard_alias(&registry, "gguf-q4-1").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                61, 228, 152, 223, 125, 58, 108, 238, 19, 205, 52, 71, 92, 74, 100, 177, 41, 26,
                21, 159, 247, 54, 77, 249, 20, 126, 181, 1, 181, 36, 206, 66
            ]
        );
        let id = standard_alias(&registry, "gguf-q5-1").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                221, 4, 229, 94, 181, 122, 78, 253, 53, 67, 149, 170, 190, 19, 60, 117, 146, 182,
                59, 88, 248, 51, 156, 28, 123, 64, 217, 211, 95, 77, 219, 6
            ]
        );
        let id = standard_alias(&registry, "gguf-q4-k").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                182, 100, 11, 74, 211, 191, 238, 179, 46, 56, 192, 198, 9, 64, 171, 204, 27, 13,
                119, 54, 181, 163, 127, 239, 226, 212, 112, 119, 104, 134, 169, 242
            ]
        );
        let id = standard_alias(&registry, "gguf-q5-k").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                44, 192, 125, 204, 152, 192, 111, 231, 12, 158, 89, 147, 241, 135, 58, 62, 233, 91,
                195, 88, 161, 176, 135, 90, 196, 47, 249, 137, 139, 158, 200, 251
            ]
        );
        let id = standard_alias(&registry, "gguf-q6-k").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                24, 131, 184, 61, 7, 56, 59, 45, 29, 35, 185, 84, 63, 209, 174, 59, 56, 98, 158,
                130, 12, 226, 224, 216, 167, 181, 49, 72, 246, 3, 80, 115
            ]
        );
        let id = standard_alias(&registry, "gguf-q2-k").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                45, 251, 190, 124, 255, 102, 3, 40, 65, 237, 3, 103, 145, 114, 248, 151, 174, 136,
                7, 141, 57, 130, 64, 147, 131, 212, 242, 8, 30, 193, 249, 249
            ]
        );
        let id = standard_alias(&registry, "gguf-q3-k").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                196, 161, 134, 104, 14, 237, 1, 160, 202, 201, 15, 151, 160, 51, 141, 98, 244, 77,
                162, 121, 66, 109, 134, 100, 165, 251, 23, 249, 124, 131, 91, 43
            ]
        );
        let id = standard_alias(&registry, "ggml-iq4-literal-codebook").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                157, 52, 175, 145, 67, 238, 6, 16, 143, 133, 60, 58, 168, 201, 164, 251, 128, 39,
                201, 19, 141, 9, 127, 177, 125, 114, 207, 213, 162, 52, 45, 118
            ]
        );
        let id = standard_alias(&registry, "gguf-iq4-nl").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                134, 36, 24, 146, 200, 69, 32, 236, 250, 158, 39, 122, 7, 23, 168, 92, 190, 243,
                225, 198, 17, 53, 59, 208, 99, 196, 63, 113, 144, 141, 187, 20
            ]
        );
        let id = standard_alias(&registry, "gguf-iq4-xs").expect("ID");
        assert_eq!(
            registry
                .resolve(&id)
                .expect("entry")
                .body_hash()
                .expect("hash")
                .digest(),
            &[
                230, 246, 50, 122, 88, 158, 240, 96, 176, 57, 24, 214, 16, 245, 235, 69, 212, 143,
                116, 213, 144, 185, 201, 116, 161, 73, 80, 235, 155, 45, 37, 76
            ]
        );
        assert_eq!(
            &crate::STANDARD_FORMAT_ALIASES[..32],
            &[
                "fp64",
                "fp32",
                "fp16",
                "bf16",
                "fp8-e4m3",
                "fp8-e5m2",
                "fp4-e2m1",
                "tf32",
                "int32",
                "int8",
                "int4",
                "int3",
                "int2",
                "nf4",
                "nvfp4",
                "mxfp4",
                "int16",
                "int64",
                "uint8",
                "uint16",
                "uint32",
                "uint64",
                "gguf-q4-0",
                "gguf-q5-0",
                "gguf-q8-0",
                "gguf-q4-1",
                "gguf-q5-1",
                "gguf-q4-k",
                "gguf-q5-k",
                "gguf-q6-k",
                "gguf-q2-k",
                "gguf-q3-k"
            ]
        );
    }
    #[test]
    fn exact_local_extent_caps_and_raw_zero_identity_are_independent() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let caps = LiteralCodebookLimits {
            entries: 16,
            lanes: 2,
            values: 32,
            bytes: 32,
        };
        let value = draft(&registry, Some("int8"), 0, 16, 2, vec![0; 32]);
        assert!(
            registry
                .validate_literal_codebook(value.clone(), caps)
                .is_ok()
        );
        for (caps, defect) in [
            (
                LiteralCodebookLimits {
                    entries: 15,
                    ..caps
                },
                LiteralCodebookDefect::EntryLimit,
            ),
            (
                LiteralCodebookLimits { lanes: 1, ..caps },
                LiteralCodebookDefect::LaneLimit,
            ),
            (
                LiteralCodebookLimits { values: 31, ..caps },
                LiteralCodebookDefect::ValueLimit,
            ),
            (
                LiteralCodebookLimits { bytes: 31, ..caps },
                LiteralCodebookDefect::ByteLimit,
            ),
        ] {
            assert_eq!(
                registry.validate_literal_codebook(value.clone(), caps),
                Err(refusal(defect))
            );
        }
        let mut wrong = value.clone();
        wrong.raw_little_endian.pop();
        assert_eq!(
            registry.validate_literal_codebook(wrong, caps),
            Err(refusal(LiteralCodebookDefect::RawLengthMismatch))
        );
        let mut wrong = value;
        wrong.raw_little_endian.push(0);
        assert_eq!(
            registry.validate_literal_codebook(wrong, caps),
            Err(refusal(LiteralCodebookDefect::RawLengthMismatch))
        );
        let id = RegisteredSemanticId::new(
            SemanticNamespace::new("numeric").expect("namespace"),
            SemanticName::new("zero-table").expect("name"),
            SemanticVersion::new(1),
            literal_codebook_schema_hash().expect("schema"),
        );
        let plus = registry
            .validate_literal_codebook(
                draft(&registry, Some("fp32"), 1, 1, 1, vec![0, 0, 0, 0]),
                LiteralCodebookLimits::default(),
            )
            .expect("positive zero");
        let minus = registry
            .validate_literal_codebook(
                draft(&registry, Some("fp32"), 1, 1, 1, vec![0, 0, 0, 128]),
                LiteralCodebookLimits::default(),
            )
            .expect("negative zero");
        let plus = RegisteredSemantic::new(id.clone(), SemanticBody::LiteralCodebook(plus));
        let minus = RegisteredSemantic::new(id, SemanticBody::LiteralCodebook(minus));
        assert_ne!(
            plus.body_hash().expect("plus hash"),
            minus.body_hash().expect("minus hash")
        );
        let mut registry = registry;
        registry.register(plus).expect("register");
        assert!(matches!(
            registry.register(minus),
            Err(NumericError::SemanticBodyConflict { .. })
        ));
    }

    #[test]
    fn q1_literal_table_exact_caps_roles_and_private_selection_refuse_precisely() {
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let value = draft(&registry, Some("int8"), 0, 2, 1, vec![255, 1]);
        let exact = LiteralCodebookLimits {
            entries: 2,
            lanes: 1,
            values: 2,
            bytes: 2,
        };
        let body = registry
            .validate_literal_codebook(value.clone(), exact)
            .expect("exact caps");
        assert_eq!(body.raw_little_endian(), &[255, 1]);
        for (limits, expected) in [
            (
                LiteralCodebookLimits {
                    entries: 1,
                    ..exact
                },
                LiteralCodebookDefect::EntryLimit,
            ),
            (
                LiteralCodebookLimits { lanes: 0, ..exact },
                LiteralCodebookDefect::LaneLimit,
            ),
            (
                LiteralCodebookLimits { values: 1, ..exact },
                LiteralCodebookDefect::ValueLimit,
            ),
            (
                LiteralCodebookLimits { bytes: 1, ..exact },
                LiteralCodebookDefect::ByteLimit,
            ),
            (
                LiteralCodebookLimits {
                    entries: 0,
                    ..exact
                },
                LiteralCodebookDefect::EntryLimit,
            ),
            (
                LiteralCodebookLimits { values: 0, ..exact },
                LiteralCodebookDefect::ValueLimit,
            ),
            (
                LiteralCodebookLimits { bytes: 0, ..exact },
                LiteralCodebookDefect::ByteLimit,
            ),
        ] {
            assert!(
                matches!(registry.validate_literal_codebook(value.clone(), limits),
                Err(NumericError::LiteralCodebook(actual)) if actual == expected)
            );
        }
        let mut wrong_role = value;
        wrong_role.roles = NumericRoleSet::new(&[NumericRole::Compute]).expect("compute role");
        assert!(matches!(
            registry.validate_literal_codebook(wrong_role, exact),
            Err(NumericError::LiteralCodebook(
                LiteralCodebookDefect::RoleMismatch
            ))
        ));
        assert!(matches!(
            initial_literal_codebook(&registry, "unregistered-table"),
            Err(NumericError::BlockProfile(
                crate::BlockProfileDefect::ReferenceAssociation
            ))
        ));
    }
}
