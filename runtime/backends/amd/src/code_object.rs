// =============================================================================
// File: code_object.rs
// Description: Fail-closed ELF64 AMDGPU/HSA code-object header contract for gfx1201.
// Example: CodeObjectContract::GFX1201_V6.validate(&bytes)
// =============================================================================

const ELF_HEADER_BYTES: usize = 64;
const ELF_CLASS_64: u8 = 2;
const ELF_DATA_LITTLE_ENDIAN: u8 = 1;
const ELF_VERSION_CURRENT: u8 = 1;
const ELF_OSABI_AMDGPU_HSA: u8 = 64;
const ELF_ABI_VERSION_HSA_V6: u8 = 4;
const ELF_TYPE_DYN: u16 = 3;
const ELF_MACHINE_AMDGPU: u16 = 224;
const ELF_MACHINE_FLAG_MASK: u32 = 0xff;
const ELF_MACHINE_GFX1201: u32 = 0x4e;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeObjectError {
    Truncated,
    InvalidMagic,
    UnsupportedClass,
    UnsupportedEndian,
    UnsupportedVersion,
    UnsupportedOsAbi,
    UnsupportedAbiVersion,
    UnsupportedElfType,
    UnsupportedMachine,
    UnsupportedTarget,
    FeatureMismatch,
    InvalidHeaderSize,
    RelocationOutOfBounds,
    RelocationAlignment,
    UnknownSymbol,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeObjectContract {
    pub exact_flags: u32,
}

impl CodeObjectContract {
    pub const GFX1201_V6: Self = Self {
        exact_flags: ELF_MACHINE_GFX1201,
    };

    pub fn validate(self, bytes: &[u8]) -> Result<(), CodeObjectError> {
        if bytes.len() < ELF_HEADER_BYTES {
            return Err(CodeObjectError::Truncated);
        }
        if &bytes[0..4] != b"\x7fELF" {
            return Err(CodeObjectError::InvalidMagic);
        }
        if bytes[4] != ELF_CLASS_64 {
            return Err(CodeObjectError::UnsupportedClass);
        }
        if bytes[5] != ELF_DATA_LITTLE_ENDIAN {
            return Err(CodeObjectError::UnsupportedEndian);
        }
        if bytes[6] != ELF_VERSION_CURRENT {
            return Err(CodeObjectError::UnsupportedVersion);
        }
        if bytes[7] != ELF_OSABI_AMDGPU_HSA {
            return Err(CodeObjectError::UnsupportedOsAbi);
        }
        if bytes[8] != ELF_ABI_VERSION_HSA_V6 {
            return Err(CodeObjectError::UnsupportedAbiVersion);
        }
        if read_u16(bytes, 16) != ELF_TYPE_DYN {
            return Err(CodeObjectError::UnsupportedElfType);
        }
        if read_u16(bytes, 18) != ELF_MACHINE_AMDGPU {
            return Err(CodeObjectError::UnsupportedMachine);
        }
        if read_u32(bytes, 20) != 1 {
            return Err(CodeObjectError::UnsupportedVersion);
        }
        let flags = read_u32(bytes, 48);
        if flags & ELF_MACHINE_FLAG_MASK != ELF_MACHINE_GFX1201 {
            return Err(CodeObjectError::UnsupportedTarget);
        }
        if flags != self.exact_flags {
            return Err(CodeObjectError::FeatureMismatch);
        }
        if read_u16(bytes, 52) as usize != ELF_HEADER_BYTES {
            return Err(CodeObjectError::InvalidHeaderSize);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelocationKind {
    Absolute64,
    Relative64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelocationContract {
    pub offset: u64,
    pub symbol_index: u32,
    pub kind: RelocationKind,
}

impl RelocationContract {
    pub fn validate(self, image_bytes: u64, symbol_count: u32) -> Result<(), CodeObjectError> {
        if self
            .offset
            .checked_add(8)
            .is_none_or(|end| end > image_bytes)
        {
            return Err(CodeObjectError::RelocationOutOfBounds);
        }
        if !self.offset.is_multiple_of(8) {
            return Err(CodeObjectError::RelocationAlignment);
        }
        if self.symbol_index >= symbol_count {
            return Err(CodeObjectError::UnknownSymbol);
        }
        Ok(())
    }
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap())
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_header() -> [u8; ELF_HEADER_BYTES] {
        let mut bytes = [0; ELF_HEADER_BYTES];
        bytes[0..4].copy_from_slice(b"\x7fELF");
        bytes[4] = ELF_CLASS_64;
        bytes[5] = ELF_DATA_LITTLE_ENDIAN;
        bytes[6] = ELF_VERSION_CURRENT;
        bytes[7] = ELF_OSABI_AMDGPU_HSA;
        bytes[8] = ELF_ABI_VERSION_HSA_V6;
        bytes[16..18].copy_from_slice(&ELF_TYPE_DYN.to_le_bytes());
        bytes[18..20].copy_from_slice(&ELF_MACHINE_AMDGPU.to_le_bytes());
        bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        bytes[48..52].copy_from_slice(&ELF_MACHINE_GFX1201.to_le_bytes());
        bytes[52..54].copy_from_slice(&(ELF_HEADER_BYTES as u16).to_le_bytes());
        bytes
    }

    #[test]
    fn exact_gfx1201_v6_code_object_passes() {
        assert_eq!(
            CodeObjectContract::GFX1201_V6.validate(&valid_header()),
            Ok(())
        );
    }

    #[test]
    fn different_target_and_feature_are_rejected() {
        let mut wrong_target = valid_header();
        wrong_target[48..52].copy_from_slice(&0x48u32.to_le_bytes());
        assert_eq!(
            CodeObjectContract::GFX1201_V6.validate(&wrong_target),
            Err(CodeObjectError::UnsupportedTarget)
        );
        let mut unknown_feature = valid_header();
        unknown_feature[48..52].copy_from_slice(&0x14eu32.to_le_bytes());
        assert_eq!(
            CodeObjectContract::GFX1201_V6.validate(&unknown_feature),
            Err(CodeObjectError::FeatureMismatch)
        );
    }

    #[test]
    fn relocations_are_bounded_to_the_image_and_symbols() {
        let relocation = RelocationContract {
            offset: 16,
            symbol_index: 2,
            kind: RelocationKind::Relative64,
        };
        assert_eq!(relocation.validate(64, 3), Ok(()));
        assert_eq!(
            RelocationContract {
                offset: 60,
                ..relocation
            }
            .validate(64, 3),
            Err(CodeObjectError::RelocationOutOfBounds)
        );
        assert_eq!(
            RelocationContract {
                symbol_index: 3,
                ..relocation
            }
            .validate(64, 3),
            Err(CodeObjectError::UnknownSymbol)
        );
    }
}
