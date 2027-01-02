// =============================================================================
// File: nano_mixer.rs
// Description: Verify the pinned BF16 draft before preparing a selected Nano profile.
// Example: let image = NanoMixerImage::read(directory)?;
// =============================================================================

//! The draft brings its own mixer projection and codebooks. Word embeddings
//! and the vocabulary projection belong to the target release. A prefetched
//! image is unbound until the target is admitted.

use super::{DFlashLoad, ImageLoadParts, image_load, read_verified, refused};
use crate::{AdmittedModel, ServingResult};
use sha2::{Digest, Sha256};
use std::path::Path;
use tenta_execution_artifact::{NEMOCHONK_RELEASE_SOURCE, NanoMixer};
use tenta_model_formats::{
    SafetensorsBudget, SafetensorsDocument, SafetensorsLimits, validate_nemochonk_mixer_config,
    validate_nemochonk_mixer_tensors,
};
use tenta_speculative::drafter::{NANO_MIXER_AFFINE, TLWU_NEMOCHONK_DFLASH as ENTRY};
mod affine;

/// A verified payload in file order. Its identity covers both producer files,
/// including their headers.
pub struct NanoMixerImage {
    bytes: Vec<u8>,
    affine: bool,
    shape: Option<NanoMixer>,
}

impl NanoMixerImage {
    /// Original matrix encoding in the sealed arena.
    pub const ENCODING: u32 = NanoMixer::ENCODING;
    /// Description of the pinned, unmodified matrix layout.
    pub const TRANSFORMATION: &'static str = NanoMixer::TRANSFORMATION;

    /// One resident step per 128 values of a converted matrix.
    #[must_use]
    pub const fn encoding(&self) -> u32 {
        if self.affine {
            NanoMixer::AFFINE_ENCODING
        } else {
            NanoMixer::ENCODING
        }
    }

    /// The draft encoding is independent of the target vocabulary.
    #[must_use]
    pub const fn is_affine(&self) -> bool {
        self.affine
    }

    /// Configuration identifier reported at load.
    #[must_use]
    pub const fn transformation(&self) -> &'static str {
        if self.affine {
            NanoMixer::AFFINE_TRANSFORMATION
        } else {
            NanoMixer::TRANSFORMATION
        }
    }

    /// The retained host buffer still includes capacity for the producer header.
    /// The receiving arena holds the selected matrix bytes and the binding.
    /// The 307,200-byte preparation band is gone by the time the arena is allocated.
    #[must_use]
    pub const fn upload_bytes(page: u64, affine: bool) -> u64 {
        let span = if affine {
            NanoMixer::AFFINE_ARENA_BYTES
        } else {
            NanoMixer::ARENA_BYTES
        };
        let [_, model] = ENTRY.files else {
            return u64::MAX;
        };
        let grain = if page == 0 { 1 } else { page };
        match (
            model.bytes.checked_next_multiple_of(grain),
            span.checked_next_multiple_of(grain),
        ) {
            (Some(source), Some(arena)) => source.saturating_add(arena),
            _ => u64::MAX,
        }
    }

    /// Check the pins against the same buffers the parsers consume.
    ///
    /// # Errors
    /// The files, the causal schedule or the BF16 matrix geometry differ.
    pub fn read(directory: &Path) -> ServingResult<Self> {
        ENTRY.admit().map_err(|error| refused(error.to_string()))?;
        let [configuration, model] = ENTRY.files else {
            return Err(refused(
                "a Nano mixer checkpoint must pin exactly two files",
            ));
        };
        let config = read_verified(directory, configuration)?;
        validate_nemochonk_mixer_config(&config).map_err(refused)?;
        let mut bytes = read_verified(directory, model)?;
        let source: [u8; 32] = Sha256::new()
            .chain_update(&config)
            .chain_update(&bytes)
            .finalize()
            .into();
        if source != NanoMixer::SOURCE {
            return Err(refused(
                "the supplied Nano DFlash2 files have a different source",
            ));
        }
        let mut budget = SafetensorsBudget::single_file(SafetensorsLimits::default())
            .map_err(|error| refused(error.to_string()))?;
        let doc = SafetensorsDocument::read(bytes.as_slice(), model.bytes, &mut budget)
            .map_err(|error| refused(error.to_string()))?;
        validate_nemochonk_mixer_tensors(&doc).map_err(refused)?;
        if doc.data_offset() != 8816
            || doc.file_len().checked_sub(doc.data_offset()) != Some(NanoMixer::BYTES)
            || !doc
                .tensors()
                .iter()
                .all(|tensor| tensor.relative_offset.is_multiple_of(256))
        {
            return Err(refused("the Nano DFlash2 payload is not in producer order"));
        }
        // The pinned length and offset above give the exact range. Keep a single buffer.
        bytes.drain(..8816);
        Ok(Self {
            bytes,
            shape: None,
            affine: false,
        })
    }

    /// Select only the requested pinned profile. Compact the verified payload
    /// in its own allocation and never touch the cached producer files.
    ///
    /// # Errors
    /// Unknown choice, bad source or invalid quantization parameters.
    pub fn prepare(directory: &Path, id: &str) -> ServingResult<Self> {
        if id == ENTRY.id {
            return Self::read(directory);
        }
        if id != NANO_MIXER_AFFINE {
            return Err(refused("unknown Nano mixer draft profile"));
        }
        let mut draft = Self::read(directory)?;
        affine::compact(&mut draft.bytes)?;
        draft.affine = true;
        Ok(draft)
    }

    /// The exact model payload to upload through the plugin.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Bind the prefetched draft once, after target admission.
    ///
    /// # Errors
    /// The target is incompatible or this image is already bound.
    pub fn bind(&mut self, model: &AdmittedModel) -> ServingResult<()> {
        let target = model.draft_target();
        let entry = if self.affine {
            super::drafter_by_id(super::CATALOGUE, NANO_MIXER_AFFINE)
                .ok_or_else(|| refused("missing affine draft entry"))?
        } else {
            &ENTRY
        };
        if self.shape.is_some() || !entry.requested_for(&target, Some(entry.id)) {
            return Err(refused(
                "Nano mixer DFlash2 needs an unbound draft and a compatible Nano Preview target",
            ));
        }
        let source = model.source();
        self.shape = Some(match source.source_domain() {
            NEMOCHONK_RELEASE_SOURCE if target.predicts && !self.affine => {
                NanoMixer::new(model.source_digest())
            }
            "gguf-artifact" if !source.is_release() && !target.predicts => {
                let tensors = source.document().tensors();
                for name in ["token_embd.weight", "output.weight"] {
                    if !tensors.iter().any(|t| {
                        t.name == name
                            && t.quantization.ggml_type() == 8
                            && matches!(
                                t.dimensions.as_slice(),
                                [3072, 262_144] | [3072, 262_144, 1, 1]
                            )
                            && t.byte_len == 262_144 * 3264
                    }) {
                        return Err(refused(format!(
                            "Nano mixer DFlash2 needs the Q8_0 {name} table in the MXFP4 GGUF"
                        )));
                    }
                }
                if self.affine {
                    NanoMixer::for_affine_gguf(model.source_digest())
                } else {
                    NanoMixer::for_gguf(model.source_digest())
                }
            }
            _ => {
                return Err(refused(
                    "choose the original Nano release or a single named Nano Preview MXFP4 GGUF",
                ));
            }
        });
        Ok(())
    }

    /// Build the plugin snapshot for the verified target.
    ///
    /// # Errors
    /// The draft is unbound, the context is unsupported or the bytes changed.
    pub fn load(&self, context: u64) -> ServingResult<DFlashLoad> {
        let shape = self
            .shape
            .ok_or_else(|| refused("bind the Nano DFlash2 draft to its target first"))?;
        if !(1..=1_048_576).contains(&context)
            || self.affine != shape.affine()
            || self.bytes.len() as u64 != shape.image_bytes()
        {
            return Err(refused("unsupported Nano DFlash2 context or image length"));
        }
        image_load(
            &ImageLoadParts {
                shape_bytes: &shape.encode(),
                source_digest: NanoMixer::SOURCE,
                transformation: self.transformation(),
                image: &self.bytes,
                layers: 5,
                hidden: 3072,
                feed_forward: 6144,
                query_heads: 16,
                kv_heads: 2,
                head_dim: 128,
                rotary_dim: 128,
                rope_base: 10_000.,
                epsilon: 1e-6,
                vocabulary: 262_144,
                context,
            },
            |length, leaves, snapshot, binding| shape.artifact(length, leaves, snapshot, binding),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_core_types::{ContentHash, SchemaId};
    use tenta_execution_artifact::ExecutionManifest;

    #[test]
    fn the_native_draft_cannot_load_before_binding_or_outside_its_context() {
        let mut image = NanoMixerImage {
            bytes: Vec::new(),
            affine: false,
            shape: None,
        };
        assert!(image.load(2048).is_err());
        image.shape = Some(NanoMixer::new([2; 32]));
        for context in [0, 2048, 1_048_577] {
            assert!(image.load(context).is_err());
        }
    }

    #[test]
    #[ignore = "reads the producer's tlwu BF16 draft"]
    fn only_a_complete_unmodified_payload_seals_for_one_target() {
        let root = Path::new(tenta_test_models::path(
            "drafters/tlwu-NemoChonk-Nano-95B-A7B-DFlash2",
        ));
        let mut image = NanoMixerImage::read(root).unwrap();
        let shape = NanoMixer::new([5; 32]);
        assert!(image.load(2048).is_err());
        image.shape = Some(shape);
        assert!(image.load(0).is_err());
        assert!(image.load(1_048_577).is_err());
        let load = image.load(1_048_576).unwrap();
        let manifest = ExecutionManifest::decode(&load.manifest).unwrap();
        let source = ContentHash::new(
            SchemaId::of_source("tentaforge-model-source").unwrap(),
            NanoMixer::SOURCE,
        );
        let another = ContentHash::new(
            SchemaId::of_source("tentaforge-model-source").unwrap(),
            [7; 32],
        );
        let seal = |meta: &[u8], m: &ExecutionManifest| NanoMixer::seal(&source, meta, m);
        assert_eq!(seal(&load.metadata, &manifest).unwrap(), shape);
        assert!(NanoMixer::seal(&another, &load.metadata, &manifest).is_err());
        assert!(seal(&NanoMixer::new([9; 32]).encode(), &manifest).is_err());
        let gguf = NanoMixer::for_gguf([5; 32]);
        assert!(seal(&gguf.encode(), &manifest).is_err());
        image.shape = Some(gguf);
        let other = image.load(2048).unwrap();
        let other_manifest = ExecutionManifest::decode(&other.manifest).unwrap();
        assert_eq!(other_manifest.profile.version, 2);
        assert!(seal(&load.metadata, &other_manifest).is_err());
        assert_eq!(seal(&other.metadata, &other_manifest).unwrap(), gguf);
        image.shape = Some(shape);
        assert!(seal(&load.metadata[..39], &manifest).is_err());
        let mut bad = manifest.clone();
        bad.tensors[0].chunks[7][3] ^= 1;
        assert!(NanoMixer::admit(&source, &bad).is_err());
        bad = manifest.clone();
        bad.spans[0].length -= 256;
        assert!(NanoMixer::admit(&source, &bad).is_err());
        bad = manifest.clone();
        bad.sections[0].length -= 1;
        assert!(NanoMixer::admit(&source, &bad).is_err());
        bad = manifest.clone();
        bad.tensors[0].encoding = 0;
        assert!(NanoMixer::admit(&source, &bad).is_err());
        bad = manifest.clone();
        bad.regions[0].state_role = 2;
        assert!(NanoMixer::admit(&source, &bad.with_derived_hashes().unwrap()).is_err());
        bad = manifest.clone();
        bad.tensors[0].provenance.push('X');
        assert!(NanoMixer::admit(&source, &bad.with_derived_hashes().unwrap()).is_err());
        bad = manifest;
        bad.binding_schema_id.push('X');
        assert!(NanoMixer::admit(&source, &bad).is_err());
        assert!(seal(&load.metadata, &bad).is_err());
        let chunks = load.chunks(image.bytes()).unwrap();
        assert_eq!(chunks[0].bytes, load.metadata);
        let mut measured = 0;
        for chunk in &chunks[1..] {
            assert_eq!(chunk.offset, measured);
            measured += chunk.bytes.len() as u64;
        }
        assert_eq!(measured, NanoMixer::BYTES);
        *image.bytes.last_mut().unwrap() ^= 1;
        assert!(image.load(2048).is_err());
        drop(image);
        let mut draft = NanoMixerImage::prepare(root, NANO_MIXER_AFFINE).unwrap();
        assert_eq!(draft.encoding(), NanoMixer::AFFINE_ENCODING);
        assert!(draft.load(2048).is_err());
        draft.shape = Some(gguf);
        assert!(draft.load(2048).is_err());
        let compact = NanoMixer::for_affine_gguf([5; 32]);
        draft.shape = Some(compact);
        let packed = draft.load(2048).unwrap();
        let stored = ExecutionManifest::decode(&packed.manifest).unwrap();
        assert_eq!(stored.profile.version, 3);
        assert_eq!(stored.tensors[0].encoding, draft.encoding());
        assert_eq!(seal(&packed.metadata, &stored).unwrap(), compact);
        assert!(seal(&other.metadata, &stored).is_err());
        assert!(seal(&packed.metadata, &other_manifest).is_err());
        assert!(seal(&NanoMixer::for_affine_gguf([6; 32]).encode(), &stored).is_err());
        draft.bytes[0] ^= 1;
        assert!(draft.load(2048).is_err());
    }
}
