// =============================================================================
// File: mtp.rs
// Description: The resident image of an MTP drafter (a model's own multi-token-prediction head):
//              its shape, the fixed order of its fifteen tensors, the one binary layout the host
//              writes and the backend reads, and the manifest that loads it.
// Example: let bytes = encode_image(shape, &records)?; let view = parse_image(&bytes)?;
// =============================================================================

//! Two models have a head here. NemoChonk Nano's, a routed block of its own file, is [`NanoMtpHead`]; the rest of this
//! module is the hybrid Qwen's.
//!
//! **One image, fifteen records in a fixed order.** The MTP head of a hybrid Qwen checkpoint is
//! one extra block (`blk.<block_count - 1>.*`) that the target's own profile leaves out of its
//! manifest. The host copies that block's tensors out of the target file **byte for byte** (no
//! re-quantisation) into one image; the backend reads it through [`parse_image`]. The head shares
//! the target's token embedding and output head, so none of those is in the image.
//!
//! Layout, every integer little-endian:
//!
//! - header, [`MTP_ALIGN`] bytes: [`MTP_IMAGE_MAGIC`], then `u32` hidden, query_heads, kv_heads,
//!   head_dim, feed_forward, rotary_dim, gated (0 or 1), record_count (always 15), then zeros;
//! - then the records in [`MTP_ROLES`] order. Each record starts on a multiple of [`MTP_ALIGN`]:
//!   `u32` format (12 `Q4_K`, 14 `Q6_K`, 0 `F32`), `u32` rows, `u32` columns, `u32` reserved (0),
//!   `u64` payload length, the payload, then zeros up to the next multiple of [`MTP_ALIGN`].
//!
//! **Payloads therefore lie 32 bytes past a 64-byte boundary** ([`MtpRecord::offset`] is absolute),
//! which every block type here tolerates (`Q4_K` and `Q6_K` blocks are 2-byte aligned at most).
//! A matrix is `rows` rows of `columns` elements, each row whole blocks of 256; a vector is one
//! row of `F32`. The records must agree with the shape ([`MtpShape`]) — the sizes are checked on
//! encode and on parse, so a backend reads an image whose geometry it need not re-derive.

use crate::dflash::{ImageManifest, content_hash, image_manifest};
use crate::{
    ChunkDigest, ExecutionArtifactRefusal, ExecutionArtifactResult, ExecutionManifest,
    ProfileDescriptor,
};
use tenta_core_types::ContentHash;

pub use crate::dflash::DFlashBinding as MtpBinding;

mod nemochonk;
pub use nemochonk::*;

/// The resident profile (version 1) a MTP drafter's manifest and snapshot carry.
pub const MTP_PROFILE_NAME: &str = "apple-mtp-drafter";
pub const MTP_PROFILE_VERSION: u32 = 1;
/// The destination encoding of the one weights tensor: the whole image.
///
/// **Fixed code 3** (`gguf-q4-k`, row-major): the image's bulk is the head's raw `Q4_K` bytes, and
/// the profile name says the rest. The brief's 200 is not a code the manifest codec admits — it
/// names registry ordinal 68, past the 67 identities `tenta-quant` registers
/// (`valid_destination_encoding`) — and a code outside 0–9 would need a registered identity.
pub const MTP_IMAGE_ENCODING: u32 = 3;
/// The one weights tensor of a MTP drafter manifest.
pub const MTP_IMAGE_TENSOR: &str = "mtp.image";
pub const MTP_IMAGE_MAGIC: [u8; 8] = *b"TFMTPv01";
/// Every record header starts on a multiple of this, and the header is this long.
pub const MTP_ALIGN: usize = 64;
/// The bytes of a record's own header, before its payload.
pub const MTP_RECORD_HEADER_BYTES: usize = 32;
/// The number of records an image holds.
pub const MTP_RECORDS: usize = 15;
/// The shape metadata's magic.
const MTP_SHAPE_MAGIC: &[u8; 8] = b"TFMTPSH1";
/// Elements of one `Q4_K` / `Q6_K` block.
const K_BLOCK_COLUMNS: u32 = 256;

/// How a record's payload is stored: the GGUF type codes the host copied it under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpFormat {
    /// 144 bytes per 256 columns of a row.
    Q4K,
    /// 210 bytes per 256 columns of a row.
    Q6K,
    /// 4 bytes an element, little-endian IEEE binary32.
    F32,
}

impl MtpFormat {
    /// The code the image writes: the GGML type number.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Q4K => 12,
            Self::Q6K => 14,
            Self::F32 => 0,
        }
    }

    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            12 => Some(Self::Q4K),
            14 => Some(Self::Q6K),
            0 => Some(Self::F32),
            _ => None,
        }
    }

    /// The bytes `rows × columns` elements occupy, `None` for a geometry this format cannot hold
    /// (empty, a K-quant row that is not whole blocks) or one that overflows.
    #[must_use]
    pub fn payload_bytes(self, rows: u32, columns: u32) -> Option<usize> {
        if rows == 0 || columns == 0 {
            return None;
        }
        let (rows, columns) = (u64::from(rows), u64::from(columns));
        let row = match self {
            Self::F32 => columns.checked_mul(4)?,
            Self::Q4K | Self::Q6K => {
                if columns % u64::from(K_BLOCK_COLUMNS) != 0 {
                    return None;
                }
                let per_block = if self == Self::Q4K { 144 } else { 210 };
                (columns / u64::from(K_BLOCK_COLUMNS)).checked_mul(per_block)?
            }
        };
        usize::try_from(row.checked_mul(rows)?).ok()
    }
}

/// The head's geometry. The target's rotary base, epsilon and vocabulary are not here: the drafter
/// runs with the target's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpShape {
    pub hidden: u32,
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub feed_forward: u32,
    pub rotary_dim: u32,
    /// Whether the query projection carries a gate beside the query (`2 × heads × head_dim` rows).
    pub gated: bool,
}

/// **The fixed record order.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpRole {
    EhProj,
    Query,
    Key,
    Value,
    Output,
    FfnGate,
    FfnUp,
    FfnDown,
    Enorm,
    Hnorm,
    AttnNorm,
    QueryNorm,
    KeyNorm,
    PostNorm,
    HeadNorm,
}

pub const MTP_ROLES: [MtpRole; MTP_RECORDS] = [
    MtpRole::EhProj,
    MtpRole::Query,
    MtpRole::Key,
    MtpRole::Value,
    MtpRole::Output,
    MtpRole::FfnGate,
    MtpRole::FfnUp,
    MtpRole::FfnDown,
    MtpRole::Enorm,
    MtpRole::Hnorm,
    MtpRole::AttnNorm,
    MtpRole::QueryNorm,
    MtpRole::KeyNorm,
    MtpRole::PostNorm,
    MtpRole::HeadNorm,
];

impl MtpRole {
    /// Whether this role is a matrix (otherwise a vector of norm scales).
    #[must_use]
    pub const fn is_matrix(self) -> bool {
        matches!(
            self,
            Self::EhProj
                | Self::Query
                | Self::Key
                | Self::Value
                | Self::Output
                | Self::FfnGate
                | Self::FfnUp
                | Self::FfnDown
        )
    }

    /// The `(rows, columns)` this role has under `shape`, `None` when a product overflows.
    #[must_use]
    pub fn geometry(self, shape: &MtpShape) -> Option<(u32, u32)> {
        let q_width = shape.query_heads.checked_mul(shape.head_dim)?;
        let kv_width = shape.kv_heads.checked_mul(shape.head_dim)?;
        let query_rows = if shape.gated {
            q_width.checked_mul(2)?
        } else {
            q_width
        };
        Some(match self {
            Self::EhProj => (shape.hidden, shape.hidden.checked_mul(2)?),
            Self::Query => (query_rows, shape.hidden),
            Self::Key | Self::Value => (kv_width, shape.hidden),
            Self::Output => (shape.hidden, q_width),
            Self::FfnGate | Self::FfnUp => (shape.feed_forward, shape.hidden),
            Self::FfnDown => (shape.hidden, shape.feed_forward),
            Self::Enorm | Self::Hnorm | Self::AttnNorm | Self::PostNorm | Self::HeadNorm => {
                (1, shape.hidden)
            }
            Self::QueryNorm | Self::KeyNorm => (1, shape.head_dim),
        })
    }
}

/// Where one record's payload lies in the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpRecord {
    pub role: MtpRole,
    pub format: MtpFormat,
    pub rows: u32,
    pub columns: u32,
    /// The absolute byte offset of the payload in the image (32 mod 64).
    pub offset: usize,
    /// The payload's bytes.
    pub len: usize,
}

/// **A parsed image**: borrowed from `bytes`, the whole image.
#[derive(Clone, Copy, Debug)]
pub struct MtpImageView<'a> {
    pub shape: MtpShape,
    pub records: [MtpRecord; MTP_RECORDS],
    pub bytes: &'a [u8],
}

impl MtpImageView<'_> {
    /// The record of `role`.
    #[must_use]
    pub fn record(&self, role: MtpRole) -> Option<&MtpRecord> {
        self.records.iter().find(|record| record.role == role)
    }

    /// The payload bytes of `role`.
    #[must_use]
    pub fn payload(&self, role: MtpRole) -> Option<&[u8]> {
        let record = self.record(role)?;
        self.bytes
            .get(record.offset..record.offset.checked_add(record.len)?)
    }
}

/// Why an image was refused. Every variant is a content refusal; none is a panic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MtpImageError {
    /// The shape has a zero width, a rotary width past the head, or a width that overflows.
    Shape(&'static str),
    BadMagic,
    /// The image ends inside a header, record header or payload.
    Truncated,
    /// Bytes remain after the last record.
    TrailingBytes,
    /// Record count other than fifteen.
    RecordCount(u32),
    /// The record at this position is not the role the fixed order puts there.
    RoleOrder {
        position: usize,
    },
    UnknownFormat(u32),
    /// A record's geometry, format or payload length is not what its role and shape require.
    Record {
        role: MtpRole,
        reason: &'static str,
    },
    /// A reserved field or padding byte is not zero.
    NonZeroPadding,
    /// A length does not fit this platform's `usize`/`u32`.
    TooLarge,
}

impl std::fmt::Display for MtpImageError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape(reason) => write!(formatter, "MTP image shape: {reason}"),
            Self::BadMagic => formatter.write_str("MTP image: bad magic"),
            Self::Truncated => formatter.write_str("MTP image: truncated"),
            Self::TrailingBytes => formatter.write_str("MTP image: bytes after the last record"),
            Self::RecordCount(count) => {
                write!(
                    formatter,
                    "MTP image: {count} records where fifteen are required"
                )
            }
            Self::RoleOrder { position } => {
                write!(
                    formatter,
                    "MTP image: record {position} is not the role the order requires"
                )
            }
            Self::UnknownFormat(code) => write!(formatter, "MTP image: unknown format code {code}"),
            Self::Record { role, reason } => write!(formatter, "MTP image: {role:?}: {reason}"),
            Self::NonZeroPadding => {
                formatter.write_str("MTP image: a reserved or padding byte is not zero")
            }
            Self::TooLarge => {
                formatter.write_str("MTP image: a length is past what this platform addresses")
            }
        }
    }
}

impl std::error::Error for MtpImageError {}

fn check_shape(shape: &MtpShape) -> Result<(), MtpImageError> {
    let widths = [
        shape.hidden,
        shape.query_heads,
        shape.kv_heads,
        shape.head_dim,
        shape.feed_forward,
        shape.rotary_dim,
    ];
    if widths.contains(&0) {
        return Err(MtpImageError::Shape("a zero width"));
    }
    if shape.rotary_dim > shape.head_dim {
        return Err(MtpImageError::Shape("a rotary width past the head"));
    }
    if shape.kv_heads > shape.query_heads || !shape.query_heads.is_multiple_of(shape.kv_heads) {
        return Err(MtpImageError::Shape(
            "query heads that are not a whole number of key/value groups",
        ));
    }
    for role in MTP_ROLES {
        if role.geometry(shape).is_none() {
            return Err(MtpImageError::Shape("a width that overflows"));
        }
    }
    Ok(())
}

/// One record checked against its role, the shape and its own payload length.
fn check_record(
    shape: &MtpShape,
    role: MtpRole,
    format: MtpFormat,
    rows: u32,
    columns: u32,
    len: usize,
) -> Result<(), MtpImageError> {
    let bad = |reason| Err(MtpImageError::Record { role, reason });
    let Some((want_rows, want_columns)) = role.geometry(shape) else {
        return bad("a geometry that overflows");
    };
    if (rows, columns) != (want_rows, want_columns) {
        return bad("rows and columns the shape does not give this role");
    }
    if !role.is_matrix() && format != MtpFormat::F32 {
        return bad("a vector that is not F32");
    }
    match format.payload_bytes(rows, columns) {
        None => bad("a geometry this format cannot hold"),
        Some(bytes) if bytes != len => {
            bad("a payload that is not the format's size for the geometry")
        }
        Some(_) => Ok(()),
    }
}

const fn align_up(value: usize) -> Option<usize> {
    match value.checked_add(MTP_ALIGN - 1) {
        Some(sum) => Some(sum & !(MTP_ALIGN - 1)),
        None => None,
    }
}

/// **The image for `records`**, which must be all fifteen roles once, in [`MTP_ROLES`] order, each
/// `(role, format, rows, columns, payload)` with a payload of exactly the format's size for the
/// geometry, and a geometry the shape gives that role.
pub fn encode_image(
    shape: MtpShape,
    records: &[(MtpRole, MtpFormat, u32, u32, &[u8])],
) -> Result<Vec<u8>, MtpImageError> {
    check_shape(&shape)?;
    if records.len() != MTP_RECORDS {
        return Err(MtpImageError::RecordCount(
            u32::try_from(records.len()).unwrap_or(u32::MAX),
        ));
    }
    let mut total = MTP_ALIGN;
    for (position, (role, format, rows, columns, payload)) in records.iter().enumerate() {
        if MTP_ROLES.get(position) != Some(role) {
            return Err(MtpImageError::RoleOrder { position });
        }
        check_record(&shape, *role, *format, *rows, *columns, payload.len())?;
        total = MTP_RECORD_HEADER_BYTES
            .checked_add(payload.len())
            .and_then(|record| total.checked_add(record))
            .and_then(align_up)
            .ok_or(MtpImageError::TooLarge)?;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| MtpImageError::TooLarge)?;
    out.extend_from_slice(&MTP_IMAGE_MAGIC);
    for word in [
        shape.hidden,
        shape.query_heads,
        shape.kv_heads,
        shape.head_dim,
        shape.feed_forward,
        shape.rotary_dim,
        u32::from(shape.gated),
        MTP_RECORDS as u32,
    ] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.resize(MTP_ALIGN, 0);
    for (_, format, rows, columns, payload) in records {
        out.extend_from_slice(&format.code().to_le_bytes());
        out.extend_from_slice(&rows.to_le_bytes());
        out.extend_from_slice(&columns.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&[0; MTP_RECORD_HEADER_BYTES - 24]);
        out.extend_from_slice(payload);
        let padded = align_up(out.len()).ok_or(MtpImageError::TooLarge)?;
        out.resize(padded, 0);
    }
    Ok(out)
}

/// **The length of the image whose records are stored as `formats`** (in [`MTP_ROLES`] order) under
/// `shape`, without building it: what placement counts before anything is read. The same figure
/// [`encode_image`] writes.
pub fn planned_image_length(
    shape: &MtpShape,
    formats: &[MtpFormat; MTP_RECORDS],
) -> Result<usize, MtpImageError> {
    check_shape(shape)?;
    let mut total = MTP_ALIGN;
    for (role, format) in MTP_ROLES.iter().zip(formats) {
        let (rows, columns) = role.geometry(shape).ok_or(MtpImageError::TooLarge)?;
        let payload = format
            .payload_bytes(rows, columns)
            .ok_or(MtpImageError::Record {
                role: *role,
                reason: "a geometry this format cannot hold",
            })?;
        total = MTP_RECORD_HEADER_BYTES
            .checked_add(payload)
            .and_then(|record| total.checked_add(record))
            .and_then(align_up)
            .ok_or(MtpImageError::TooLarge)?;
    }
    Ok(total)
}

/// A cursor over the image that never panics.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8], MtpImageError> {
        let end = self.at.checked_add(length).ok_or(MtpImageError::TooLarge)?;
        let piece = self
            .bytes
            .get(self.at..end)
            .ok_or(MtpImageError::Truncated)?;
        self.at = end;
        Ok(piece)
    }

    fn word(&mut self) -> Result<u32, MtpImageError> {
        let piece: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| MtpImageError::Truncated)?;
        Ok(u32::from_le_bytes(piece))
    }

    fn wide(&mut self) -> Result<u64, MtpImageError> {
        let piece: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| MtpImageError::Truncated)?;
        Ok(u64::from_le_bytes(piece))
    }

    fn zeros(&mut self, length: usize) -> Result<(), MtpImageError> {
        if self.take(length)?.iter().any(|byte| *byte != 0) {
            return Err(MtpImageError::NonZeroPadding);
        }
        Ok(())
    }
}

/// **Parses and fully validates an image**: magic, shape, count, the role order, every record's
/// format, geometry and length against its role and the shape, zero padding, and no byte past the
/// last record. Borrows `bytes`; allocates nothing.
pub fn parse_image(bytes: &[u8]) -> Result<MtpImageView<'_>, MtpImageError> {
    let mut cursor = Cursor { bytes, at: 0 };
    if cursor.take(8)? != MTP_IMAGE_MAGIC {
        return Err(MtpImageError::BadMagic);
    }
    let mut words = [0_u32; 8];
    for word in &mut words {
        *word = cursor.word()?;
    }
    let [
        hidden,
        query_heads,
        kv_heads,
        head_dim,
        feed_forward,
        rotary_dim,
        gated,
        count,
    ] = words;
    cursor.zeros(MTP_ALIGN - 40)?;
    let shape = MtpShape {
        hidden,
        query_heads,
        kv_heads,
        head_dim,
        feed_forward,
        rotary_dim,
        gated: match gated {
            0 => false,
            1 => true,
            _ => return Err(MtpImageError::Shape("a gated flag that is not 0 or 1")),
        },
    };
    check_shape(&shape)?;
    if count as usize != MTP_RECORDS {
        return Err(MtpImageError::RecordCount(count));
    }
    let mut records = Vec::with_capacity(MTP_RECORDS);
    for role in MTP_ROLES {
        let code = cursor.word()?;
        let format = MtpFormat::from_code(code).ok_or(MtpImageError::UnknownFormat(code))?;
        let rows = cursor.word()?;
        let columns = cursor.word()?;
        if cursor.word()? != 0 {
            return Err(MtpImageError::NonZeroPadding);
        }
        let len = usize::try_from(cursor.wide()?).map_err(|_| MtpImageError::TooLarge)?;
        cursor.zeros(MTP_RECORD_HEADER_BYTES - 24)?;
        check_record(&shape, role, format, rows, columns, len)?;
        let offset = cursor.at;
        cursor.take(len)?;
        let padded = align_up(cursor.at).ok_or(MtpImageError::TooLarge)?;
        cursor.zeros(padded - cursor.at)?;
        records.push(MtpRecord {
            role,
            format,
            rows,
            columns,
            offset,
            len,
        });
    }
    if cursor.at != bytes.len() {
        return Err(MtpImageError::TrailingBytes);
    }
    let records: [MtpRecord; MTP_RECORDS] = records
        .try_into()
        .map_err(|_| MtpImageError::RecordCount(0))?;
    Ok(MtpImageView {
        shape,
        records,
        bytes,
    })
}

fn refused(reason: &str) -> ExecutionArtifactRefusal {
    ExecutionArtifactRefusal::Invalid {
        message: format!("MTP drafter: {reason}"),
    }
}

/// **The drafter profile's descriptor** (version 1): its name and version, the hash of the layout
/// rule it names and its schema reference.
pub fn mtp_profile_ref() -> ExecutionArtifactResult<ProfileDescriptor> {
    Ok(ProfileDescriptor {
        name: MTP_PROFILE_NAME.to_owned(),
        version: MTP_PROFILE_VERSION,
        body_hash: content_hash(
            "tentaforge-mtp-profile",
            1,
            b"apple-mtp-drafter/1: TFMTPv01 image, 64-byte header, fifteen records in the fixed role order, each a 32-byte record header and a raw GGUF payload (q4_k, q6_k or f32), 64-byte record alignment",
        )?,
        schema_ref: content_hash("tentaforge-profile-schema", 1, MTP_PROFILE_NAME.as_bytes())?,
    })
}

/// Whether a profile descriptor names the MTP drafter profile, by name and version.
#[must_use]
pub fn is_mtp_profile(name: &str, version: u32) -> bool {
    name == MTP_PROFILE_NAME && version == MTP_PROFILE_VERSION
}

/// **Encodes a MTP shape** as the drafter load's resident metadata: a magic, then seven `u32`s
/// (the fields of [`MtpShape`] in declaration order, `gated` as 0 or 1).
#[must_use]
pub fn encode_mtp_shape(shape: &MtpShape) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + 7 * 4);
    out.extend_from_slice(MTP_SHAPE_MAGIC);
    for word in [
        shape.hidden,
        shape.query_heads,
        shape.kv_heads,
        shape.head_dim,
        shape.feed_forward,
        shape.rotary_dim,
        u32::from(shape.gated),
    ] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
}

/// **Decodes a MTP load's metadata**, refusing anything that is not exactly one valid shape.
pub fn decode_mtp_shape(bytes: &[u8]) -> ExecutionArtifactResult<MtpShape> {
    let malformed = || refused("the metadata is malformed");
    let mut cursor = Cursor { bytes, at: 0 };
    if cursor.take(8).map_err(|_| malformed())? != MTP_SHAPE_MAGIC {
        return Err(malformed());
    }
    let mut words = [0_u32; 7];
    for word in &mut words {
        *word = cursor.word().map_err(|_| malformed())?;
    }
    if cursor.at != bytes.len() {
        return Err(malformed());
    }
    let [
        hidden,
        query_heads,
        kv_heads,
        head_dim,
        feed_forward,
        rotary_dim,
        gated,
    ] = words;
    let shape = MtpShape {
        hidden,
        query_heads,
        kv_heads,
        head_dim,
        feed_forward,
        rotary_dim,
        gated: match gated {
            0 => false,
            1 => true,
            _ => return Err(malformed()),
        },
    };
    check_shape(&shape).map_err(|_| malformed())?;
    Ok(shape)
}

/// **A MTP load's manifest and metadata** (the same pair a DFlash load has).
pub type MtpArtifact = crate::dflash::DFlashArtifact;

/// **Builds a MTP load's manifest**: one weights span holding the image as one tensor
/// ([`MTP_IMAGE_TENSOR`], encoding [`MTP_IMAGE_ENCODING`]) whose ADR-0035 leaves are `leaves`, and
/// a constants span holding the encoded shape as the resident metadata section — the DFlash
/// builder's own, under the MTP profile. `image_length` must be a whole number of
/// [`MTP_ALIGN`] bytes, at least a header and fifteen record headers.
pub fn mtp_artifact(
    shape: &MtpShape,
    image_length: u64,
    leaves: Vec<ChunkDigest>,
    snapshot_hash: ContentHash,
    binding: &MtpBinding,
) -> ExecutionArtifactResult<MtpArtifact> {
    check_shape(shape).map_err(|error| refused(&error.to_string()))?;
    let least = (MTP_ALIGN * (1 + MTP_RECORDS)) as u64;
    if image_length < least || !image_length.is_multiple_of(MTP_ALIGN as u64) {
        return Err(refused(
            "the image is not a whole number of aligned records",
        ));
    }
    let metadata = encode_mtp_shape(shape);
    let manifest: ExecutionManifest = image_manifest(&ImageManifest {
        profile: mtp_profile_ref()?,
        metadata: &metadata,
        image_length,
        leaves,
        snapshot_hash,
        binding,
        tensor_name: MTP_IMAGE_TENSOR,
        encoding: MTP_IMAGE_ENCODING,
        provenance: "mtp",
    })?;
    Ok(MtpArtifact { manifest, metadata })
}

#[cfg(test)]
mod mtp_tests {
    use super::*;
    use tenta_core_types::SchemaId;

    /// A shape small enough to build in a test and whole in 256-column blocks everywhere.
    fn small() -> MtpShape {
        MtpShape {
            hidden: 256,
            query_heads: 2,
            kv_heads: 1,
            head_dim: 128,
            feed_forward: 256,
            rotary_dim: 64,
            gated: true,
        }
    }

    /// The stock Qwen 3.8 27B head's shape.
    fn stock() -> MtpShape {
        MtpShape {
            hidden: 5120,
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            feed_forward: 17408,
            rotary_dim: 64,
            gated: true,
        }
    }

    fn format_of(role: MtpRole) -> MtpFormat {
        match role {
            MtpRole::Value | MtpRole::FfnDown => MtpFormat::Q6K,
            role if role.is_matrix() => MtpFormat::Q4K,
            _ => MtpFormat::F32,
        }
    }

    /// Payloads of `shape`: the byte at position `n` of record `r` is `(r * 31 + n) as u8`.
    fn payloads(shape: &MtpShape) -> Vec<(MtpRole, MtpFormat, u32, u32, Vec<u8>)> {
        MTP_ROLES
            .iter()
            .enumerate()
            .map(|(index, role)| {
                let (rows, columns) = role.geometry(shape).expect("geometry");
                let format = format_of(*role);
                let len = format.payload_bytes(rows, columns).expect("size");
                let bytes = (0..len).map(|n| (index * 31 + n) as u8).collect();
                (*role, format, rows, columns, bytes)
            })
            .collect()
    }

    fn encoded(shape: MtpShape) -> Vec<u8> {
        let owned = payloads(&shape);
        let borrowed: Vec<_> = owned
            .iter()
            .map(|(role, format, rows, columns, bytes)| {
                (*role, *format, *rows, *columns, bytes.as_slice())
            })
            .collect();
        encode_image(shape, &borrowed).expect("an image")
    }

    #[test]
    fn the_stock_geometry_is_the_files() {
        let shape = stock();
        let sizes: Vec<(MtpRole, u32, u32)> = MTP_ROLES
            .iter()
            .map(|role| {
                let (rows, columns) = role.geometry(&shape).expect("geometry");
                (*role, rows, columns)
            })
            .collect();
        assert_eq!(sizes[0], (MtpRole::EhProj, 5120, 10240));
        assert_eq!(sizes[1], (MtpRole::Query, 12288, 5120));
        assert_eq!(sizes[2], (MtpRole::Key, 1024, 5120));
        assert_eq!(sizes[4], (MtpRole::Output, 5120, 6144));
        assert_eq!(sizes[7], (MtpRole::FfnDown, 5120, 17408));
        assert_eq!(sizes[11], (MtpRole::QueryNorm, 1, 256));
        // The GGUF directory's own byte distances: eh_proj is 29,491,200 bytes in Q4_K.
        assert_eq!(MtpFormat::Q4K.payload_bytes(5120, 10240), Some(29_491_200));
        assert_eq!(MtpFormat::Q6K.payload_bytes(5120, 17408), Some(73_113_600));
    }

    #[test]
    fn an_image_round_trips_with_aligned_records() {
        let shape = small();
        let bytes = encoded(shape);
        assert_eq!(bytes.len() % MTP_ALIGN, 0);
        let view = parse_image(&bytes).expect("parsed");
        assert_eq!(view.shape, shape);
        assert_eq!(view.bytes.len(), bytes.len());
        let owned = payloads(&shape);
        for ((role, format, rows, columns, payload), record) in owned.iter().zip(&view.records) {
            assert_eq!(record.role, *role);
            assert_eq!(record.format, *format);
            assert_eq!((record.rows, record.columns), (*rows, *columns));
            assert_eq!(record.len, payload.len());
            assert_eq!(record.offset % MTP_ALIGN, MTP_RECORD_HEADER_BYTES);
            assert_eq!(view.payload(*role), Some(payload.as_slice()));
        }
        assert_eq!(MTP_ROLES.len(), 15);
        assert_eq!(&bytes[..8], b"TFMTPv01");
    }

    #[test]
    fn the_planned_length_is_the_encoded_length() {
        for shape in [small(), stock()] {
            let formats = MTP_ROLES.map(format_of);
            let planned = planned_image_length(&shape, &formats).expect("a length");
            if shape == small() {
                assert_eq!(planned, encoded(shape).len());
            } else {
                // 64 + the fifteen records' padded sizes; the GGUF directory's own byte counts.
                assert!(planned > 263_208_960 && planned < 263_400_000, "{planned}");
                assert_eq!(planned % MTP_ALIGN, 0);
            }
        }
    }

    #[test]
    fn the_layout_is_the_documented_bytes() {
        let bytes = encoded(small());
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("word"));
        assert_eq!(
            [8, 12, 16, 20, 24, 28, 32, 36].map(word),
            [256, 2, 1, 128, 256, 64, 1, 15]
        );
        // The first record header starts right after the 64-byte header.
        assert_eq!(word(64), 12);
        assert_eq!(word(68), 256);
        assert_eq!(word(72), 512);
        assert_eq!(word(76), 0);
        let length = u64::from_le_bytes(bytes[80..88].try_into().expect("length"));
        assert_eq!(length, 256 * (512 / 256) * 144);
        assert!(bytes[88..96].iter().all(|byte| *byte == 0));
        assert_eq!(bytes[96], 0);
        assert_eq!(bytes[97], 1);
    }

    #[test]
    fn every_rejection_path_is_a_refusal() {
        let shape = small();
        let good = encoded(shape);
        assert!(parse_image(&good).is_ok());

        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            parse_image(&bad_magic).unwrap_err(),
            MtpImageError::BadMagic
        );

        for cut in [0, 7, 40, 63, 64, 90, good.len() - 1] {
            assert!(parse_image(&good[..cut]).is_err(), "cut at {cut}");
        }

        let mut longer = good.clone();
        longer.push(0);
        assert_eq!(
            parse_image(&longer).unwrap_err(),
            MtpImageError::TrailingBytes
        );

        let mut count = good.clone();
        count[36] = 14;
        assert_eq!(
            parse_image(&count).unwrap_err(),
            MtpImageError::RecordCount(14)
        );

        let mut gated = good.clone();
        gated[32] = 2;
        assert!(matches!(
            parse_image(&gated).unwrap_err(),
            MtpImageError::Shape(_)
        ));

        let mut header_padding = good.clone();
        header_padding[50] = 1;
        assert_eq!(
            parse_image(&header_padding).unwrap_err(),
            MtpImageError::NonZeroPadding
        );

        let mut reserved = good.clone();
        reserved[76] = 1;
        assert_eq!(
            parse_image(&reserved).unwrap_err(),
            MtpImageError::NonZeroPadding
        );

        let mut format = good.clone();
        format[64] = 99;
        assert_eq!(
            parse_image(&format).unwrap_err(),
            MtpImageError::UnknownFormat(99)
        );

        // A format that is a real one but not the payload's size.
        let mut wrong_format = good.clone();
        wrong_format[64] = 14;
        assert!(matches!(
            parse_image(&wrong_format).unwrap_err(),
            MtpImageError::Record {
                role: MtpRole::EhProj,
                ..
            }
        ));

        let mut length = good.clone();
        length[80] ^= 0x40;
        assert!(parse_image(&length).is_err());

        let mut geometry = good.clone();
        geometry[69] = 0;
        assert!(matches!(
            parse_image(&geometry).unwrap_err(),
            MtpImageError::Record { .. }
        ));

        // Padding after a payload must be zero: the last record is 32 + 1024 bytes, so 32 bytes
        // of padding follow its payload.
        let view = parse_image(&good).expect("parsed");
        let last = view.records[MTP_RECORDS - 1];
        let mut tail = good.clone();
        let end = last.offset + last.len;
        assert!(end < tail.len(), "the last record has padding to test");
        tail[end] = 1;
        assert_eq!(
            parse_image(&tail).unwrap_err(),
            MtpImageError::NonZeroPadding
        );
    }

    #[test]
    fn a_wrong_role_order_count_or_payload_is_refused_on_encode() {
        let shape = small();
        let owned = payloads(&shape);
        let borrowed = |owned: &[(MtpRole, MtpFormat, u32, u32, Vec<u8>)]| {
            owned
                .iter()
                .map(|(role, format, rows, columns, bytes)| {
                    (*role, *format, *rows, *columns, bytes.clone())
                })
                .collect::<Vec<_>>()
        };
        let run = |records: &[(MtpRole, MtpFormat, u32, u32, Vec<u8>)]| {
            let slices: Vec<_> = records
                .iter()
                .map(|(role, format, rows, columns, bytes)| {
                    (*role, *format, *rows, *columns, bytes.as_slice())
                })
                .collect();
            encode_image(shape, &slices)
        };
        assert!(run(&borrowed(&owned)).is_ok());

        let mut swapped = borrowed(&owned);
        swapped.swap(2, 3);
        assert!(matches!(
            run(&swapped).unwrap_err(),
            MtpImageError::RoleOrder { position: 2 }
        ));

        let short = borrowed(&owned[..14]);
        assert_eq!(run(&short).unwrap_err(), MtpImageError::RecordCount(14));

        let mut truncated = borrowed(&owned);
        truncated[5].4.pop();
        assert!(matches!(
            run(&truncated).unwrap_err(),
            MtpImageError::Record {
                role: MtpRole::FfnGate,
                ..
            }
        ));

        let mut wrong_rows = borrowed(&owned);
        wrong_rows[0].2 += 1;
        assert!(matches!(
            run(&wrong_rows).unwrap_err(),
            MtpImageError::Record {
                role: MtpRole::EhProj,
                ..
            }
        ));

        // A vector must be F32 and a K-quant row whole blocks.
        let mut vector = borrowed(&owned);
        vector[8].1 = MtpFormat::Q4K;
        assert!(run(&vector).is_err());
        assert_eq!(MtpFormat::Q4K.payload_bytes(1, 100), None);
        assert_eq!(MtpFormat::F32.payload_bytes(0, 4), None);

        let mut shapeless = shape;
        shapeless.rotary_dim = 0;
        assert!(matches!(
            encode_image(shapeless, &[]).unwrap_err(),
            MtpImageError::Shape(_)
        ));
    }

    #[test]
    fn a_shape_round_trips_and_a_damaged_one_is_refused() {
        let shape = stock();
        let bytes = encode_mtp_shape(&shape);
        assert_eq!(&bytes[..8], b"TFMTPSH1");
        assert_eq!(bytes.len(), 36);
        assert_eq!(decode_mtp_shape(&bytes).expect("decoded"), shape);
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(decode_mtp_shape(&longer).is_err());
        assert!(decode_mtp_shape(&bytes[..bytes.len() - 1]).is_err());
        let mut gated = bytes.clone();
        gated[32] = 3;
        assert!(decode_mtp_shape(&gated).is_err());
    }

    fn hash(value: u8) -> ContentHash {
        ContentHash::new(
            SchemaId::new("tentaforge-model-snapshot", 1).expect("id"),
            [value; 32],
        )
    }

    fn binding() -> MtpBinding {
        MtpBinding {
            id: "draft-v1".to_owned(),
            version: 1,
            hash: hash(2),
        }
    }

    #[test]
    fn a_mtp_manifest_encodes_decodes_and_is_content_addressed_stably() {
        let shape = small();
        let length = encoded(shape).len() as u64;
        let leaves = vec![[7_u8; 32]; crate::chunk_count(length).expect("count")];
        let artifact =
            mtp_artifact(&shape, length, leaves.clone(), hash(1), &binding()).expect("artifact");
        let bytes = artifact.manifest.encode().expect("encoded");
        let decoded = ExecutionManifest::decode(&bytes).expect("decoded");
        assert_eq!(decoded, artifact.manifest);
        assert!(is_mtp_profile(
            &decoded.profile.name,
            decoded.profile.version
        ));
        assert_eq!(decoded.profile, mtp_profile_ref().expect("profile"));
        assert_eq!(decode_mtp_shape(&artifact.metadata).expect("shape"), shape);
        let tensor = &decoded.tensors[0];
        assert_eq!(tensor.name, MTP_IMAGE_TENSOR);
        assert_eq!(tensor.encoding, MTP_IMAGE_ENCODING);
        assert_eq!(tensor.length, length);
        // The same inputs are the same address; another snapshot is another one.
        let again =
            mtp_artifact(&shape, length, leaves.clone(), hash(1), &binding()).expect("again");
        assert_eq!(
            again.manifest.content_address().expect("address"),
            artifact.manifest.content_address().expect("address")
        );
        let other = mtp_artifact(&shape, length, leaves, hash(9), &binding()).expect("other");
        assert_ne!(
            other.manifest.content_address().expect("address"),
            artifact.manifest.content_address().expect("address")
        );
        // A length that is not whole records is refused.
        assert!(mtp_artifact(&shape, length - 1, Vec::new(), hash(1), &binding()).is_err());
        assert!(mtp_artifact(&shape, 64, Vec::new(), hash(1), &binding()).is_err());
    }

    #[test]
    fn the_profile_is_distinct_from_the_dflash_one() {
        let mtp = mtp_profile_ref().expect("mtp");
        let dflash = crate::dflash_profile().expect("dflash");
        assert_ne!(mtp.name, dflash.name);
        assert_ne!(mtp.body_hash, dflash.body_hash);
        assert!(!crate::is_dflash_profile(&mtp.name, mtp.version));
        assert!(!is_mtp_profile(&dflash.name, dflash.version));
    }
}
