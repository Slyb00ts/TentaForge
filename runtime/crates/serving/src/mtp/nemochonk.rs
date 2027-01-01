// =============================================================================
// File: mtp/nemochonk.rs
// Description: Load Nano's prediction block from an admitted release or a pinned GGUF sidecar.
// Example: let image = NanoMtpImage::load_pinned(entry, directory)?; let load = image.load(context)?;
// =============================================================================

//! The original safetensors release carries its own prediction block. Read it under the target's admission.
//! GGUF targets use a separate pinned file. Its directory supplies the head's 27 tensors by name, dimensions and
//! type. Leave the extra copies of the embedding and output head in the file and verify the checksum while reading.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use sha2::{Digest, Sha256};
use tenta_execution_artifact::{
    NANO_MTP_TENSORS, NanoMtpHead, nano_mtp_artifact, nano_mtp_tensor_name,
};
use tenta_model_formats::{
    GgufHeader, GgufLimits, GgufMetadata, GgufReadConstruction, GgufReadInput,
};
use tenta_speculative::drafter::{DrafterEntry, DrafterKind, PinnedFile};

use super::{MtpLoad, refused};
use crate::error::ServingResult;

/// The conversion this module performs, recorded beside every image: the head's tensors copied raw.
pub const NANO_MTP_TRANSFORMATION: &str = "gguf-nemochonk-nextn-raw/1";

/// The bytes of one read of the sidecar.
const PIECE_BYTES: usize = 8 << 20;

/// One tensor's way from the file into the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cut {
    /// Its first byte in the file.
    from: u64,
    /// Its first byte in the image.
    to: usize,
    bytes: usize,
}

/// **Reads a sidecar's header**: the head its directory stores, and where each of its tensors lies.
fn read_head(
    file: impl Read,
    file_len: u64,
    path: &Path,
) -> ServingResult<(NanoMtpHead, Vec<Cut>)> {
    let named = |reason: String| refused(format!("{}: {reason}", path.display()));
    let mut read = GgufReadConstruction::holding(
        GgufReadInput::Reader {
            reader: file,
            file_len,
        },
        GgufLimits::default(),
    );
    let header = GgufHeader::read(&mut read)
        .map_err(|_| named(format!("the header is unreadable: {:?}", read.refusal())))?;
    tenta_model_formats::validate_nemochonk_directory("mtp", &[&header]).map_err(named)?;
    let mut types = Vec::with_capacity(NANO_MTP_TENSORS.len());
    let mut starts = Vec::with_capacity(NANO_MTP_TENSORS.len());
    for (name, _) in NANO_MTP_TENSORS {
        let name = nano_mtp_tensor_name(name);
        let own = header
            .tensors()
            .iter()
            .find(|tensor| tensor.name == name)
            .ok_or_else(|| named(format!("there is no tensor {name}")))?;
        types.push(own.quantization.ggml_type());
        starts.push(
            header
                .data_offset()
                .checked_add(own.relative_offset)
                .ok_or_else(|| named(format!("{name} lies past any file")))?,
        );
    }
    let types = <[u32; NANO_MTP_TENSORS.len()]>::try_from(types)
        .map_err(|_| named("the head's tensors are not all there".to_owned()))?;
    let head = NanoMtpHead::of(types).map_err(|error| named(error.to_string()))?;
    let cuts = head
        .tensors()
        .iter()
        .zip(starts)
        .map(|(&(_, offset, geometry), from)| {
            Some(Cut {
                from,
                to: usize::try_from(offset).ok()?,
                bytes: usize::try_from(geometry.bytes()).ok()?,
            })
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| named("the head is longer than memory".to_owned()))?;
    Ok((head, cuts))
}

/// Copies what of every cut lies in `piece`, the file's bytes from `at` on, to its place in the image; `None` for a cut
/// that ends past the image.
fn copy_cuts(piece: &[u8], at: u64, cuts: &[Cut], image: &mut [u8]) -> Option<()> {
    let end = at + piece.len() as u64;
    for cut in cuts {
        let first = cut.from.max(at);
        let last = (cut.from + cut.bytes as u64).min(end);
        if first < last {
            let own = piece.get((first - at) as usize..(last - at) as usize)?;
            let to = cut.to + (first - cut.from) as usize;
            image.get_mut(to..to + own.len())?.copy_from_slice(own);
        }
    }
    Some(())
}

/// The one file of `entry`, which must be a prediction head shipped beside its target.
fn sidecar(entry: &DrafterEntry) -> ServingResult<&PinnedFile> {
    entry.admit().map_err(|error| refused(error.to_string()))?;
    match (entry.kind, entry.files) {
        (DrafterKind::Mtp, [file]) => Ok(file),
        _ => Err(refused(format!(
            "the entry {} is no prediction head of one file",
            entry.id
        ))),
    }
}

/// Opens the pinned file and holds its length to the pin.
fn open(path: &Path, file: &PinnedFile) -> ServingResult<File> {
    let failed = |error: std::io::Error| refused(format!("{}: {error}", path.display()));
    let handle = File::open(path).map_err(failed)?;
    let metadata = handle.metadata().map_err(failed)?;
    if !metadata.is_file() || metadata.len() != file.bytes {
        return Err(refused(format!(
            "{} is {} bytes; the catalogue pins {}",
            path.display(),
            metadata.len(),
            file.bytes
        )));
    }
    Ok(handle)
}

/// **The head a pinned sidecar holds, from its header alone**: what placement needs before anything is loaded. The
/// conversion holds the whole file to its pin.
///
/// # Errors
///
/// An entry that is no such sidecar, a file that is not there or of another length, and a directory that is not the
/// head's, by tensor and type.
pub fn pinned_nano_head(entry: &DrafterEntry, directory: &Path) -> ServingResult<NanoMtpHead> {
    let file = sidecar(entry)?;
    let path = directory.join(file.path);
    let handle = open(&path, file)?;
    Ok(read_head(BufReader::new(handle), file.bytes, &path)?.0)
}

/// **A converted Nano head**: what it is, and the raw image of its tensors.
#[derive(Debug)]
pub struct NanoMtpImage {
    pub head: NanoMtpHead,
    /// The whole image, every tensor where [`NanoMtpHead::tensors`] places it.
    pub bytes: Vec<u8>,
    /// The admitted release identity or the SHA-256 of the complete sidecar.
    pub source_digest: [u8; 32],
}

impl NanoMtpImage {
    /// Use the embedded block of the admitted target. Reuse its authenticated file handles.
    ///
    /// # Errors
    ///
    /// A target other than the original Nano release or a changed source tensor.
    pub fn from_admitted(model: &super::AdmittedModel) -> ServingResult<Self> {
        if model.source().source_domain() != tenta_execution_artifact::NEMOCHONK_RELEASE_SOURCE {
            return Err(refused(
                "an embedded Nano head requires the original Nano release",
            ));
        }
        let source_digest = model.source_digest();
        let head =
            NanoMtpHead::for_release(source_digest).map_err(|error| refused(error.to_string()))?;
        let bytes = model
            .source()
            .nano_prediction()
            .map_err(|error| refused(error.to_string()))?;
        Ok(Self {
            head,
            bytes,
            source_digest,
        })
    }

    /// The actual conversion the image and snapshot describe.
    #[must_use]
    pub const fn transformation(&self) -> &'static str {
        if self.head.release_source().is_some() {
            tenta_execution_artifact::NANO_RELEASE_MTP_TRANSFORMATION
        } else {
            NANO_MTP_TRANSFORMATION
        }
    }

    /// **Cuts the head out of a fetched sidecar in one read**: every byte passes the digest, the head's are kept, and an
    /// image whose file is not the pinned one is dropped.
    ///
    /// # Errors
    ///
    /// What [`pinned_nano_head`] refuses, a read that fails, and a file whose length or SHA-256 is not the pin's.
    pub fn load_pinned(entry: &DrafterEntry, directory: &Path) -> ServingResult<Self> {
        let file = sidecar(entry)?;
        let path = directory.join(file.path);
        let failed = |error: std::io::Error| refused(format!("{}: {error}", path.display()));
        let mut handle = open(&path, file)?;
        let (head, cuts) = read_head(BufReader::new(&handle), file.bytes, &path)?;
        handle.seek(SeekFrom::Start(0)).map_err(failed)?;
        let length = usize::try_from(head.image_bytes())
            .map_err(|_| refused("the head's image is longer than memory"))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|error| refused(format!("the head's image: {error}")))?;
        bytes.resize(length, 0);
        let mut piece = vec![0_u8; PIECE_BYTES];
        let mut digest = Sha256::new();
        let mut at = 0_u64;
        let mut reader = handle.take(file.bytes.saturating_add(1));
        loop {
            let read = reader.read(&mut piece).map_err(failed)?;
            let own = piece.get(..read).unwrap_or_default();
            if own.is_empty() {
                break;
            }
            digest.update(own);
            copy_cuts(own, at, &cuts, &mut bytes)
                .ok_or_else(|| refused("a tensor of the head ends past its image"))?;
            at += read as u64;
        }
        let source_digest: [u8; 32] = digest.finalize().into();
        let hex: String = source_digest.iter().map(|b| format!("{b:02x}")).collect();
        if at != file.bytes || hex != file.sha256 {
            return Err(refused(format!(
                "{} is {at} bytes with SHA-256 {hex}; the catalogue pins {} bytes with SHA-256 {}",
                path.display(),
                file.bytes,
                file.sha256
            )));
        }
        Ok(Self {
            head,
            bytes,
            source_digest,
        })
    }

    /// **The load this image is written through**: a manifest whose one weights tensor is the image, the head's types as
    /// its metadata, and a snapshot of one layer as wide as the target for a seat context of `context` positions. The
    /// head turns no position into a rotation, as the target turns none.
    ///
    /// # Errors
    ///
    /// None for an image [`Self::load_pinned`] made.
    pub fn load(&self, context: u64) -> ServingResult<MtpLoad> {
        if self
            .head
            .release_source()
            .is_some_and(|digest| digest != self.source_digest)
        {
            return Err(refused("the embedded Nano head names a different source"));
        }
        if self.bytes.len() as u64 != self.head.image_bytes() {
            return Err(refused("the Nano head image has the wrong length"));
        }
        let target = tenta_core_types::ModelShape::nemochonk_nano();
        // the hidden rows of its shared expert, as many as each routed one has
        let expert_rows = self
            .head
            .tensor("ffn_up_shexp.weight")
            .map_or(0, |own| own.1.rows);
        crate::dflash::image_load(
            &crate::dflash::ImageLoadParts {
                shape_bytes: &self.head.encode(),
                source_digest: self.source_digest,
                transformation: self.transformation(),
                image: &self.bytes,
                layers: 1,
                hidden: target.hidden as u64,
                feed_forward: expert_rows,
                query_heads: target.query_heads as u64,
                kv_heads: target.kv_heads as u64,
                head_dim: target.head_dim as u64,
                rotary_dim: target.rotary_dim as u64,
                rope_base: target.rope_base,
                epsilon: target.epsilon,
                vocabulary: u32::try_from(target.vocabulary)
                    .map_err(|_| refused("the vocabulary does not fit 32 bits"))?,
                context,
            },
            |_, leaves, snapshot, binding| nano_mtp_artifact(&self.head, leaves, snapshot, binding),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_model_formats::{PlannedTensor, QuantizationType as Q, WrittenValue, write_gguf};
    use tenta_speculative::drafter::{CATALOGUE, SERVING_NEMOCHONK_MTP, drafter_by_id};

    /// The metadata every published sidecar carries, as far as the reader asks for it.
    fn metadata() -> Vec<(String, WrittenValue)> {
        let schedule = |value: &dyn Fn(usize) -> i32| {
            WrittenValue::Int32Array((0..41).map(value).collect::<Vec<_>>())
        };
        let attention = |layer: usize| matches!(layer, 3 | 7 | 12 | 17 | 22 | 27 | 32 | 36 | 40);
        let dense = |layer: usize| matches!(layer, 0 | 1 | 38 | 39);
        let bare = |layer: usize| matches!(layer, 2 | 6 | 11 | 16 | 21 | 26 | 31 | 35);
        let mut entries = vec![(
            "general.architecture".to_owned(),
            WrittenValue::String("nemochonk".to_owned()),
        )];
        let mut own = |key: &str, value| entries.push((format!("nemochonk.{key}"), value));
        for (key, value) in [
            ("block_count", 41),
            ("nextn_predict_layers", 1),
            ("embedding_length", 3072),
            ("vocab_size", 262_144),
            ("context_length", 1_048_576),
            ("attention.head_count", 16),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("ssm.conv_kernel", 4),
            ("ssm.group_count", 24),
            ("ssm.state_size", 128),
            ("ssm.time_step_rank", 24),
            ("ssm.inner_size", 1536),
            ("expert_count", 512),
            ("expert_shared_count", 1),
            ("expert_gating_func", 2),
            ("expert_used_count", 10),
            ("moe_latent_size", 768),
        ] {
            own(key, WrittenValue::Uint32(value));
        }
        for (key, value) in [
            ("expert_weights_scale", 3.16),
            ("attention.layer_norm_epsilon", 1e-6),
            ("attention.layer_norm_rms_epsilon", 1e-5),
        ] {
            own(key, WrittenValue::Float32(value));
        }
        own(
            "router_bias_space",
            WrittenValue::String("score".to_owned()),
        );
        own("expert_weights_norm", WrittenValue::Bool(true));
        own(
            "attention.head_count_kv",
            schedule(&|layer| i32::from(attention(layer))),
        );
        own(
            "feed_forward_length",
            schedule(&|layer| if dense(layer) { 12_288 } else { 0 }),
        );
        own(
            "expert_feed_forward_length",
            schedule(&|layer| if dense(layer) || bare(layer) { 0 } else { 4096 }),
        );
        entries
    }

    /// The directory of a sidecar as a publisher writes one, its dense matrices as `dense`.
    fn directory(dense: Q) -> Vec<PlannedTensor> {
        let tensor = |name: String, dimensions: &[u64], quantization| PlannedTensor {
            name,
            dimensions: dimensions.to_vec(),
            quantization,
        };
        let copies = ["output.weight", "token_embd.weight"]
            .map(|name| tensor(name.to_owned(), &[3072, 262_144], dense));
        let own = NANO_MTP_TENSORS.map(|(name, dimensions)| {
            let stored = match name {
                "ffn_gate_inp.weight" | "indexer.proj.weight" => Q::F32,
                _ if dimensions.len() == 1 => Q::F32,
                _ if name.ends_with("_exps.weight") => Q::Mxfp4,
                _ => dense,
            };
            tensor(nano_mtp_tensor_name(name), dimensions, stored)
        });
        copies.into_iter().chain(own).collect()
    }

    /// The header of a file of `tensors` without a payload byte, and the length the whole file would have.
    fn header(metadata: &[(String, WrittenValue)], tensors: &[PlannedTensor]) -> (Vec<u8>, u64) {
        let mut bytes = Vec::new();
        write_gguf(&mut bytes, metadata, tensors, |_, _| {
            Err("the header alone".to_owned())
        })
        .expect_err("no payload is written");
        let payload = tensors
            .iter()
            .map(|own| own.byte_len().expect("a size").next_multiple_of(32))
            .sum::<u64>();
        let length = bytes.len() as u64 + payload;
        (bytes, length)
    }

    fn read(
        metadata: &[(String, WrittenValue)],
        tensors: &[PlannedTensor],
    ) -> ServingResult<(NanoMtpHead, Vec<Cut>)> {
        let (bytes, length) = header(metadata, tensors);
        read_head(bytes.as_slice(), length, Path::new("a sidecar"))
    }

    /// **A sidecar is read by its own metadata and types**, whatever its dense matrices are stored in, and the copies of
    /// the target's embedding and output head stay in the file.
    #[test]
    fn a_sidecars_header_names_the_head_and_where_it_lies() {
        for dense in [Q::Q8_0, Q::Bf16] {
            let tensors = directory(dense);
            let (head, cuts) = read(&metadata(), &tensors).expect("a head");
            let start = header(&metadata(), &tensors).0.len() as u64;
            let copies = tensors[..2]
                .iter()
                .map(|own| own.byte_len().expect("a size"));
            let mut from = start + copies.sum::<u64>();
            assert_eq!(cuts.len(), head.tensors().len());
            for (cut, (name, offset, geometry)) in cuts.iter().zip(head.tensors()) {
                assert_eq!((cut.from, cut.to as u64), (from, offset), "{name}");
                assert_eq!(cut.bytes as u64, geometry.bytes());
                from += geometry.bytes().next_multiple_of(32);
            }
            let projection = head.tensor("nextn.eh_proj.weight").expect("one");
            assert_eq!(projection.1.ggml_type, dense.ggml_type());
        }
    }

    /// **Every other file is refused by what is wrong with it**: the target's own metadata, a tensor of a type the model
    /// does not store it in, one of other dimensions, one missing.
    #[test]
    fn a_file_that_is_not_the_head_is_refused_by_name() {
        let said = |metadata: &[(String, WrittenValue)], tensors: &[PlannedTensor]| {
            read(metadata, tensors).expect_err("refused").to_string()
        };
        let whole = directory(Q::Q8_0);
        let mut target = metadata();
        target.retain(|(key, _)| key != "nemochonk.nextn_predict_layers");
        assert!(said(&target, &whole).contains("nextn_predict_layers"));
        let at = |name: &str| {
            let name = nano_mtp_tensor_name(name);
            whole.iter().position(|own| own.name == name).expect("one")
        };
        let mut other = whole.clone();
        other[at("ffn_up_exps.weight")].quantization = Q::Q8_0;
        let refusal = said(&metadata(), &other);
        assert!(
            refusal.contains("ffn_up_exps") && refusal.contains(Q::Q8_0.name()),
            "{refusal}"
        );
        let mut other = whole.clone();
        other[at("nextn.eh_proj.weight")].dimensions = vec![3072, 6144];
        assert!(said(&metadata(), &other).contains("nextn.eh_proj"));
        let mut other = whole.clone();
        other.remove(at("nextn.shared_head_norm.weight"));
        assert!(said(&metadata(), &other).contains("nextn.shared_head_norm"));
    }

    /// **The image is the same however the reads fall**: a tensor cut by a read's end, several in one read, and the
    /// bytes between them left out.
    #[test]
    fn a_tensor_is_whole_whatever_reads_it_came_in() {
        let file: Vec<u8> = (0..200_u32).map(|n| (n * 7) as u8).collect();
        let cuts = [(90, 0, 60), (10, 64, 5), (30, 72, 33)].map(|(from, to, bytes)| Cut {
            from,
            to,
            bytes,
        });
        let mut wanted = vec![0_u8; 112];
        for cut in cuts {
            let from = cut.from as usize;
            wanted[cut.to..cut.to + cut.bytes].copy_from_slice(&file[from..from + cut.bytes]);
        }
        for read in [1, 7, 31, 64, 200] {
            let mut image = vec![0_u8; 112];
            for (at, piece) in file.chunks(read).enumerate() {
                copy_cuts(piece, (at * read) as u64, &cuts, &mut image).expect("it fits");
            }
            assert_eq!(image, wanted, "{read} bytes a read");
        }
        assert!(copy_cuts(&file, 0, &cuts, &mut [0; 104]).is_none());
    }

    const SIDECARS: [&str; 3] = [
        "ggml-org-nemochonk-nano-mtp",
        "unsloth-nemochonk-nano-mtp-q8_0",
        "unsloth-nemochonk-nano-mtp-bf16",
    ];

    #[test]
    fn an_entry_without_a_sidecar_is_refused() {
        for entry in CATALOGUE {
            assert_eq!(
                sidecar(entry).is_ok(),
                SIDECARS.contains(&entry.id),
                "{}",
                entry.id
            );
        }
        for id in SIDECARS {
            let entry = drafter_by_id(CATALOGUE, id).expect("a pinned Nano sidecar");
            assert_eq!(entry.files.len(), 1);
            assert!(sidecar(entry).is_ok());
        }
        let release = drafter_by_id(
            CATALOGUE,
            tenta_speculative::drafter::EMBEDDED_NEMOCHONK_MTP,
        )
        .expect("the embedded Nano head");
        assert!(release.files.is_empty());
        assert!(sidecar(release).is_err());
    }

    /// **The published sidecars, whole**: each one's image is its tensors' bytes in the file, and its load is under the
    /// Nano head's profile.
    #[test]
    #[ignore = "reads the published sidecars of NemoChonk Nano, 12 GB"]
    fn the_published_sidecars_convert() {
        let mut converted = 0;
        for id in SIDECARS {
            let entry = drafter_by_id(CATALOGUE, id).expect("a pinned Nano sidecar");
            let directory = Path::new(tenta_test_models::path("drafter-cache")).join(entry.id);
            if !directory.is_dir() {
                eprintln!("skipped: no {}", entry.id);
                continue;
            }
            let planned = pinned_nano_head(entry, &directory).expect("a head");
            let started = std::time::Instant::now();
            let image = NanoMtpImage::load_pinned(entry, &directory).expect("an image");
            eprintln!(
                "{}: {} bytes in {:?}",
                entry.id,
                image.bytes.len(),
                started.elapsed()
            );
            assert_eq!(image.head, planned);
            assert_eq!(image.bytes.len() as u64, planned.image_bytes());
            let path = directory.join(entry.files[0].path);
            let mut file = File::open(&path).expect("the file");
            let (_, cuts) =
                read_head(BufReader::new(&file), entry.files[0].bytes, &path).expect("the header");
            for cut in cuts {
                let ends = [cut.from, cut.from + cut.bytes as u64 - 16];
                let own = [cut.to, cut.to + cut.bytes - 16];
                for (from, to) in ends.into_iter().zip(own) {
                    let mut stored = [0_u8; 16];
                    file.seek(SeekFrom::Start(from)).expect("a seek");
                    file.read_exact(&mut stored).expect("a read");
                    assert_eq!(stored, image.bytes[to..to + 16]);
                }
            }
            let load = image.load(1024).expect("a load");
            load.snapshot.admit().expect("a snapshot the ABI admits");
            assert_eq!(
                NanoMtpHead::decode(&load.metadata).expect("a head"),
                planned
            );
            converted += 1;
        }
        assert!(converted > 0, "no sidecar under the test models");
    }

    #[test]
    fn embedded_head_requires_the_admitted_source_and_the_whole_image() {
        let mut image = NanoMtpImage {
            bytes: Vec::new(),
            head: NanoMtpHead::for_release([7; 32]).unwrap(),
            source_digest: [8; 32],
        };
        assert_eq!(image.transformation(), "safetensors-nemochonk-embedded/1");
        assert!(
            image
                .load(2048)
                .err()
                .unwrap()
                .to_string()
                .contains("different source")
        );
        image.source_digest = [7; 32];
        assert!(
            image
                .load(2048)
                .err()
                .unwrap()
                .to_string()
                .contains("wrong length")
        );
    }

    /// A GGUF sidecar describes a layer of the target's width with no rotary embedding.
    #[test]
    fn a_load_describes_the_head_under_its_own_profile() {
        let entry = drafter_by_id(CATALOGUE, SERVING_NEMOCHONK_MTP).expect("the entry");
        assert_eq!(entry.kind, DrafterKind::Mtp);
        let (head, _) = read(&metadata(), &directory(Q::Q8_0)).expect("a head");
        let target = tenta_core_types::ModelShape::nemochonk_nano();
        let image = NanoMtpImage {
            bytes: vec![0; head.image_bytes() as usize],
            head,
            source_digest: [9; 32],
        };
        let load = image.load(2048).expect("a load");
        load.snapshot.admit().expect("a snapshot the ABI admits");
        let shape = &load.snapshot.shape;
        assert_eq!((shape.layers, shape.context), (1, 2048));
        assert_eq!((shape.hidden, shape.feed_forward), (3072, 4096));
        assert_eq!((shape.rotary_dim, shape.rope_base_bits), (0, 0));
        assert_eq!(shape.vocabulary, target.vocabulary as u64);
        let manifest =
            tenta_execution_artifact::ExecutionManifest::decode(&load.manifest).expect("decoded");
        assert!(tenta_execution_artifact::is_nano_mtp_profile(
            &manifest.profile.name,
            manifest.profile.version
        ));
        assert_eq!(manifest.tensors[0].length, head.image_bytes());
        assert_eq!(load.metadata, head.encode());
    }
}
