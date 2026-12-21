// =============================================================================
// File: muse_image.rs
// Description: Shared resident image for the Muse Glimmer single-card and tensor group tests.
// Example: let image = Image::read();
// =============================================================================

use std::io::{Read, Seek, SeekFrom};
use tenta_execution_artifact::{BindingSchemaExpectation, ResidentMetadata};

/// **Meta's INT4 release as `Q4_K`**, the oracle's reference file (`muse_glimmer_oracle.rs` in `tenta-reference`).
const MODEL: &str = "muse-glimmer/meta-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";

/// **The image a load of Meta's file carries**: its resident metadata (the serving crate's, the `decode-v1` binding) and
/// its weights and constants spans, every source's bytes read from the file as stored.
pub(super) struct Image {
    pub(super) metadata: ResidentMetadata,
    pub(super) weights: Vec<u8>,
    pub(super) constants: Vec<u8>,
}

impl Image {
    pub(super) fn read() -> Self {
        use tenta_model_formats::{
            GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
        };
        let path = tenta_test_models::path(MODEL);
        let mut read = GgufReadConstruction::<std::io::Empty>::holding(
            GgufReadInput::Path {
                path: path.to_owned().into(),
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).expect("read");
        let GgufReadOutcome::Ready(ready) = read.into_ready() else {
            panic!("not read");
        };
        let schema = tenta_serving::ManifestProducer::decoder_binding_schema().expect("the schema");
        let binding = BindingSchemaExpectation {
            id: schema.id().as_str().to_owned(),
            version: schema.version().get(),
            hash: schema.canonical_hash().clone(),
        };
        let metadata =
            tenta_serving::muse_glimmer_artifact::muse_glimmer_resident(ready.document(), &binding)
                .expect("the resident metadata")
                .metadata;
        let end = |span: u32| {
            metadata
                .sources
                .iter()
                .filter(|source| source.destination_span == span)
                .map(|source| (source.destination_offset + source.destination_length) as usize)
                .max()
                .unwrap_or(0)
        };
        let (mut weights, mut constants) = (vec![0_u8; end(0)], vec![0_u8; end(1)]);
        let mut file = std::fs::File::open(path).expect("the file");
        for source in &metadata.sources {
            let mut bytes = vec![0_u8; source.source_byte_length as usize];
            file.seek(SeekFrom::Start(source.source_byte_offset))
                .expect("seek");
            file.read_exact(&mut bytes).expect("the source's bytes");
            let into = if source.destination_span == 0 {
                &mut weights
            } else {
                &mut constants
            };
            let at = source.destination_offset as usize;
            let written = tenta_execution_artifact::write_resident_tensor(
                source,
                &bytes,
                &mut into[at..at + source.destination_length as usize],
            )
            .expect("the resident record");
            assert_eq!(written as u64, source.destination_length, "{}", source.name);
        }
        Self {
            metadata,
            weights,
            constants,
        }
    }
}
