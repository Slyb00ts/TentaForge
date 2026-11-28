// =============================================================================
// File: descriptor.rs
// Description: AMDHSA kernel descriptor ABI and validation of fields required by gfx1201.
// Example: KernelDescriptor::default().validate_gfx1201(0x1000)
// =============================================================================

pub const KERNEL_CODE_PROPERTY_KERNARG_SEGMENT_PTR: u16 = 1 << 3;
pub const KERNEL_CODE_PROPERTY_WAVEFRONT_SIZE32: u16 = 1 << 10;
const ALLOWED_CODE_PROPERTIES: u16 =
    KERNEL_CODE_PROPERTY_KERNARG_SEGMENT_PTR | KERNEL_CODE_PROPERTY_WAVEFRONT_SIZE32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescriptorError {
    ReservedField,
    InvalidEntryOffset,
    EntryAddressOverflow,
    EntryAlignment,
    UnsupportedCodeProperties,
    Wave32Required,
    Wave64Required,
    KernargPointerRequired,
    KernargPreloadUnsupported,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelDescriptor {
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    reserved0: [u8; 4],
    pub kernel_code_entry_byte_offset: i64,
    reserved1: [u8; 20],
    pub compute_pgm_rsrc3: u32,
    pub compute_pgm_rsrc1: u32,
    pub compute_pgm_rsrc2: u32,
    pub kernel_code_properties: u16,
    pub kernarg_preload: u16,
    reserved3: [u8; 4],
}

impl KernelDescriptor {
    #[must_use]
    pub fn gfx1201(
        kernarg_size: u32,
        kernel_code_entry_byte_offset: i64,
        compute_pgm_rsrc1: u32,
        compute_pgm_rsrc2: u32,
        compute_pgm_rsrc3: u32,
    ) -> Self {
        Self {
            kernarg_size,
            kernel_code_entry_byte_offset,
            compute_pgm_rsrc1,
            compute_pgm_rsrc2,
            compute_pgm_rsrc3,
            kernel_code_properties: KERNEL_CODE_PROPERTY_KERNARG_SEGMENT_PTR
                | KERNEL_CODE_PROPERTY_WAVEFRONT_SIZE32,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn gfx1201_wave64(
        kernarg_size: u32,
        kernel_code_entry_byte_offset: i64,
        compute_pgm_rsrc1: u32,
        compute_pgm_rsrc2: u32,
        compute_pgm_rsrc3: u32,
    ) -> Self {
        Self {
            kernarg_size,
            kernel_code_entry_byte_offset,
            compute_pgm_rsrc1,
            compute_pgm_rsrc2,
            compute_pgm_rsrc3,
            kernel_code_properties: KERNEL_CODE_PROPERTY_KERNARG_SEGMENT_PTR,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut bytes = [0; 64];
        bytes[0..4].copy_from_slice(&self.group_segment_fixed_size.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.private_segment_fixed_size.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.kernarg_size.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.reserved0);
        bytes[16..24].copy_from_slice(&self.kernel_code_entry_byte_offset.to_le_bytes());
        bytes[24..44].copy_from_slice(&self.reserved1);
        bytes[44..48].copy_from_slice(&self.compute_pgm_rsrc3.to_le_bytes());
        bytes[48..52].copy_from_slice(&self.compute_pgm_rsrc1.to_le_bytes());
        bytes[52..56].copy_from_slice(&self.compute_pgm_rsrc2.to_le_bytes());
        bytes[56..58].copy_from_slice(&self.kernel_code_properties.to_le_bytes());
        bytes[58..60].copy_from_slice(&self.kernarg_preload.to_le_bytes());
        bytes[60..64].copy_from_slice(&self.reserved3);
        bytes
    }

    pub fn validate_gfx1201(&self, descriptor_address: u64) -> Result<u64, DescriptorError> {
        self.validate_gfx1201_wavefront(descriptor_address, true)
    }

    pub fn validate_gfx1201_wave64(&self, descriptor_address: u64) -> Result<u64, DescriptorError> {
        self.validate_gfx1201_wavefront(descriptor_address, false)
    }

    fn validate_gfx1201_wavefront(
        &self,
        descriptor_address: u64,
        wavefront_size32: bool,
    ) -> Result<u64, DescriptorError> {
        if self.reserved0 != [0; 4] || self.reserved1 != [0; 20] || self.reserved3 != [0; 4] {
            return Err(DescriptorError::ReservedField);
        }
        let offset = u64::try_from(self.kernel_code_entry_byte_offset)
            .map_err(|_| DescriptorError::InvalidEntryOffset)?;
        if offset == 0 {
            return Err(DescriptorError::InvalidEntryOffset);
        }
        let entry = descriptor_address
            .checked_add(offset)
            .ok_or(DescriptorError::EntryAddressOverflow)?;
        if entry % 256 != 0 {
            return Err(DescriptorError::EntryAlignment);
        }
        if self.kernel_code_properties & !ALLOWED_CODE_PROPERTIES != 0 {
            return Err(DescriptorError::UnsupportedCodeProperties);
        }
        let descriptor_wave32 =
            self.kernel_code_properties & KERNEL_CODE_PROPERTY_WAVEFRONT_SIZE32 != 0;
        if wavefront_size32 && !descriptor_wave32 {
            return Err(DescriptorError::Wave32Required);
        }
        if !wavefront_size32 && descriptor_wave32 {
            return Err(DescriptorError::Wave64Required);
        }
        if self.kernel_code_properties & KERNEL_CODE_PROPERTY_KERNARG_SEGMENT_PTR == 0 {
            return Err(DescriptorError::KernargPointerRequired);
        }
        if self.kernarg_preload != 0 {
            return Err(DescriptorError::KernargPreloadUnsupported);
        }
        Ok(entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    fn descriptor() -> KernelDescriptor {
        KernelDescriptor {
            kernarg_size: 16,
            kernel_code_entry_byte_offset: 0x100,
            compute_pgm_rsrc1: 0xe00c_0000,
            compute_pgm_rsrc2: 0x84,
            kernel_code_properties: KERNEL_CODE_PROPERTY_KERNARG_SEGMENT_PTR
                | KERNEL_CODE_PROPERTY_WAVEFRONT_SIZE32,
            ..KernelDescriptor::default()
        }
    }

    #[test]
    fn layout_matches_public_amdhsa() {
        assert_eq!(size_of::<KernelDescriptor>(), 64);
        assert_eq!(align_of::<KernelDescriptor>(), 8);
        assert_eq!(
            offset_of!(KernelDescriptor, kernel_code_entry_byte_offset),
            16
        );
        assert_eq!(offset_of!(KernelDescriptor, compute_pgm_rsrc3), 44);
        assert_eq!(offset_of!(KernelDescriptor, compute_pgm_rsrc1), 48);
        assert_eq!(offset_of!(KernelDescriptor, compute_pgm_rsrc2), 52);
        assert_eq!(offset_of!(KernelDescriptor, kernel_code_properties), 56);
    }

    #[test]
    fn exact_gfx1201_descriptor_passes() {
        let descriptor = descriptor();
        assert_eq!(descriptor.validate_gfx1201(0x1000), Ok(0x1100));
        assert_eq!(descriptor.to_bytes().len(), 64);
        assert_eq!(
            i64::from_le_bytes(descriptor.to_bytes()[16..24].try_into().unwrap()),
            0x100
        );
    }

    #[test]
    fn mismatched_wave_and_offset_are_rejected() {
        let mut wrong_wave = descriptor();
        wrong_wave.kernel_code_properties &= !KERNEL_CODE_PROPERTY_WAVEFRONT_SIZE32;
        assert_eq!(
            wrong_wave.validate_gfx1201(0x1000),
            Err(DescriptorError::Wave32Required)
        );
        let mut wrong_offset = descriptor();
        wrong_offset.kernel_code_entry_byte_offset = 4;
        assert_eq!(
            wrong_offset.validate_gfx1201(0x1000),
            Err(DescriptorError::EntryAlignment)
        );
    }
}
