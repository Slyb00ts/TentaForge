// =============================================================================
// File: image.rs
// Description: `image-decode` v1 (owner decision 2026-10-09, ADR-0047 task-level vision amendment): a JPEG or PNG file read header first without allocating, its whole decode demand computed before any pixel is decoded, then decoded into packed rgb8 with the EXIF orientation applied.
// Example: let header = ImageHeader::read(&bytes, &IMAGE_LIMITS)?; let demand = header.decode_demand(); let image = decode_rgb(&bytes, &header)?;
// =============================================================================

//! **What a client sends is a file, and the server decodes it** (owner decision 2026-10-09,
//! superseding processors.md decision 5 and S4-21 for the task routes). This module is the one
//! place the host turns a JPEG or PNG file into the packed `rgb8` frame every image profile starts
//! from ([`crate::frame::Frame`]).
//!
//! **Header first, without allocating.** [`ImageHeader::read`] walks the file's own structure —
//! JPEG markers up to the end of the image, PNG chunks up to the first `IDAT` — and refuses
//! everything the limits or the decoders would refuse before a byte is allocated: the format, the
//! sides and pixels against [`ImageLimits`], the coding process, the sample precision and the
//! colour model. It reads the EXIF orientation as it goes.
//!
//! **Decoded for a profile** (TF-P02-080 slice D). The serving path decodes a file for the
//! profile that will prepare it ([`ImageInput`]): a JPEG straight into the rows the profile's
//! resize reads, with no `rgb8` image and no orientation copy, funded by
//! [`ImageHeader::input_demand`] and [`ImageHeader::input_prepare_demand`]; a PNG whole, as below.
//!
//! **Funded before it is decoded.** [`ImageHeader::decode_demand`] is every byte [`decode_rgb`] may
//! hold at once: the output, the decoders' own buffers (bounded from the header: coefficient planes
//! of a progressive or multi-scan JPEG, a PNG's row buffers), the metadata copies, and the
//! orientation copy. A JPEG decoded on several participants of the shared CPU pool (TF-P02-080
//! slice C) holds each participant's scratch instead of the one-thread decoder's band buffers;
//! the demand funds the larger of the two, for the most participants a lease can grant, and the
//! calling thread allocates all of it (the pool's workers allocate nothing). The caller reserves
//! it from its account first. The bound is checked against the real allocator peak by the
//! crate's controls.
//!
//! **The two decoders.** JPEG: the crate's own [`crate::jpeg`] decoder (TF-P02-080 slice B1),
//! bit-identical to `zune-jpeg` 0.5.15 scalar strict — the decoder that defined v1 until then and
//! is now its test oracle — on every file of the v1 sampling family, by the arithmetic annex
//! `evidence/TF-P02-080/jpeg-b1-20261012/image-decode-v1-annex.md`; every buffer it holds is
//! allocated with `try_reserve_exact`. PNG: `png` 0.18.1 (`#![forbid(unsafe_code)]`), into a
//! buffer this module allocates the same way; the choice is recorded in the ADR-0047 amendment.
//! The walk's JPEG rules below name `zune-jpeg` where the rule was measured on it; each still
//! bounds the project-owned decoder's work the same way.
//!
//! **Colour.** JPEG: one component is grey and is replicated; three components are YCbCr (JFIF,
//! ITU-T T.871, full range BT.601) or RGB when an Adobe marker says so, converted by the decoder;
//! four components (CMYK, YCCK) are refused. PNG: palettes are expanded, grey is replicated,
//! 16-bit samples keep their high byte, alpha is dropped (the stored colour, no compositing). No
//! ICC profile or gamma chunk is applied.

use std::io::Cursor;

/// The stage name and version in a profile's stage list.
pub const IMAGE_DECODE: &str = "image-decode/1";

/// The bounds a file must fit before it is decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageLimits {
    /// The largest file, in bytes.
    pub max_encoded_bytes: u64,
    /// The largest side, stored or upright, in pixels.
    pub max_side: u32,
    /// The largest area, in pixels.
    pub max_pixels: u64,
}

impl ImageLimits {
    /// **The largest [`ImageHeader::decode_demand`] any file within these limits can have**: the
    /// bound a server keeps free for one image request beside its held graphs. A side `w`, `h` of
    /// at most `max_side` with `w · h ≤ max_pixels` gives `w + h ≤ max_side + min(max_side,
    /// max_pixels / max_side)`, which bounds every MCU-aligned plane; four is the largest sampling
    /// factor.
    #[must_use]
    pub fn worst_decode_demand(&self) -> u64 {
        let p = self.max_pixels;
        let s = u64::from(self.max_side);
        let sides = s + s.min(p / s.max(1));
        let rgb = 3 * p;
        let aligned_area = p + 31 * sides + 31 * 31;
        let rows = (256 * 3 * (s + 31) * 4).max(crate::jpeg::scratch_bound(3, 4, 4, s + 31));
        let jpeg = 2 * 3 * aligned_area
            + rows
            + 3 * self.max_encoded_bytes
            + JPEG_BYTES_PER_APP_SEGMENT * u64::from(MAX_JPEG_METADATA_SEGMENTS);
        let png = p + 16 * (8 * s + 1) + (512 << 10) + PNG_ANCILLARY_BYTES as u64;
        rgb + rgb + jpeg.max(png) + DECODER_FIXED_BYTES
    }
}

impl ImageLimits {
    /// **The largest [`ImageHeader::input_demand`] plus [`ImageHeader::input_prepare_demand`] any
    /// file within these limits can have for `profile`** (TF-P02-080 slice D): the bound a server
    /// keeps free for one image request beside its held graphs. A fused JPEG holds no image: its
    /// decoder's buffers with their converted rows, the plan and the compact rows the resize reads
    /// (at most twice the canvas side of rows of at most twice the side of pixels), then the tensor,
    /// the band rows and, transposed, the content by columns. A PNG holds its image and its
    /// oriented copy, then the preparation.
    #[must_use]
    pub fn worst_input_demand(&self, profile: &crate::profile::Profile) -> u64 {
        use crate::prepare::row_taps_bytes;
        use crate::resize::column_taps_bytes;
        let p = self.max_pixels;
        let s = u64::from(self.max_side);
        let side = u64::from(profile.fit.side);
        let sides = s + s.min(p / s.max(1));
        let rgb = 3 * p;
        let aligned_area = p + 31 * sides + 31 * 31;
        let aligned = s + 31;
        let one_thread = 256 * 3 * aligned * 4 + 3 * aligned;
        let parallel =
            crate::jpeg::scratch_bound(3, 4, 4, aligned) + crate::jpeg::own_rows_bound(aligned);
        let decoder = 2 * 3 * aligned_area + one_thread.max(parallel) + DECODER_FIXED_BYTES;
        // At most `2 · side` rows and columns are read on each axis.
        let plan = 8 * (s + 1)
            + column_taps_bytes(2 * side)
            + row_taps_bytes(2 * side)
            + column_taps_bytes(2 * side);
        let rows = 2 * side * 3 * 2 * side;
        let participants = tenta_cpu_simd::pool::MAX_PARTICIPANTS as u64;
        let finish = 12 * side * side + 3 * side * side + participants * (9 * side + 6 * side);
        let jpeg = decoder + plan + rows + finish;
        let png = rgb
            + rgb
            + p
            + 16 * (8 * s + 1)
            + (512 << 10)
            + PNG_ANCILLARY_BYTES as u64
            + DECODER_FIXED_BYTES
            + profile.prepare_demand(crate::frame::FrameFormat::Rgb8, 1, self.max_side);
        jpeg.max(png)
    }
}

/// `image-decode` v1's limits: a 32 MiB file; sides up to 16,384 (the frame limit); at most
/// `2²⁴` pixels, so the decoded `rgb8` image is at most 48 MiB — the accepted frame-byte bound of
/// every way into the server (pm-decisions.md S4-4, revision 4).
pub const IMAGE_LIMITS: ImageLimits = ImageLimits {
    max_encoded_bytes: 32 << 20,
    max_side: crate::frame::MAX_FRAME_SIDE,
    max_pixels: 1 << 24,
};

/// The most scans a JPEG may have. A progressive file of a few dozen scans is ordinary; a file of
/// thousands is a work bomb whose every scan walks the whole coefficient plane.
pub const MAX_JPEG_SCANS: u32 = 256;

/// **The most APPn and COM segments a JPEG may have** (critic review of `a9a65652`, finding 1).
/// A photograph carries a handful (JFIF, EXIF, XMP, an ICC profile in a few chunks, an MPF index);
/// 1,024 bounds that and the decoder's per-segment records (an ICC chunk's 32-byte record, an
/// EXIF/XMP copy) with it. The quadratic cost that first motivated the cap — `zune-jpeg` 0.5.15
/// calls `reassemble_extended_xmp` after *every* header-phase marker (`decoder.rs`), sorting and
/// scanning all stored extended-XMP pieces each time — is now removed at its root: this walk
/// refuses any extended-XMP APP1 segment (round 4, below), so the decoder stores none and the
/// per-marker call is skipped. The total number of segments in the file is separately capped by
/// [`MAX_JPEG_SEGMENTS`], so no marker that is not an APPn/COM (which this cap does not
/// count) can drive that per-marker work unbounded either.
pub const MAX_JPEG_METADATA_SEGMENTS: u32 = 1024;

/// **The most marker segments of any kind a JPEG may have, anywhere in the file** (critic review
/// of `490206c3`). `zune-jpeg` 0.5.15 does per-marker work after every header-phase marker, and its
/// progressive loop (`mcu_prog.rs`) parses every non-scan marker between scans too (DHT, DQT, DRI,
/// APPn, unknown markers), so the bound counts every segment — SOS included — wherever it stands,
/// not only those before the first scan. Real files carry far fewer: a camera or encoder baseline
/// file 6 to 13, a libjpeg-turbo or `jpegtran` progressive file 24 (10 scans, a DHT before most);
/// the most a legitimate file within the other caps can need is 1,024 APPn/COM plus 256 scans
/// each with its SOS and a table or restart segment or two, about 2,100. 4,096 keeps that margin
/// and bounds the decoder's per-marker passes whatever the markers are.
pub const MAX_JPEG_SEGMENTS: u32 = 4096;

/// **The most Huffman tables a JPEG may define** (critic review of `490206c3`, round 5). One DHT
/// segment may hold many tables (an empty one is 17 bytes), and `zune-jpeg` 0.5.15 builds each
/// one's 512-entry lookup tables as it parses it, about 0.25 µs a table: 32 MiB of empty tables
/// took 505 ms to decode (release, the round-5 measurement), whatever the segment count. Real files
/// define 4 (baseline) to 10 (a libjpeg-turbo progressive file); a progressive file that
/// redefines up to four tables before each of its 256 scans needs 1,032. 2,048 bounds the work to
/// about half a millisecond.
pub const MAX_JPEG_HUFFMAN_TABLES: u32 = 2048;

/// **The most entropy-decoding work a JPEG's scans may declare**, in coefficient visits (critic
/// review of `490206c3`, round 5). Each scan visits every block of each of its components, and in
/// each block every coefficient of its spectral band; the decoder's cost per block also carries a
/// fixed overhead, counted as two visits. A scan's work is therefore `Σ blocks(c) · (2 + band)`
/// over its components, with `band = Se − Ss + 1` (64 for a sequential scan), and the file's work
/// is the sum over its scans, computed from the frame and scan headers before decoding. Measured
/// on `zune-jpeg` 0.5.15 (release, AMD Ryzen 9 7950X): up to about 5.7 ns a visit where visits
/// dominate (restart markers cost more per visit, but they are paid for in file bytes); a file of
/// 256 progressive scans that spends its 32 MiB on whole-band refinements decoded in 1.15 s before
/// this bound. `2²⁷` (eight visits a pixel at `2²⁴` pixels) admits a baseline file at the pixel
/// limit (66 visits a block, 52 M at 4:4:4) and libjpeg-turbo's default progressive script at the
/// pixel limit in 4:4:4 (124 M) or 4:2:0 (68 M). The decode time is not proportional to the
/// file's size: a scan whose data runs out still does all its declared work (see
/// [`JPEG_HUFFMAN_LOOKAHEAD_BITS`]), so a file of a few hundred bytes can cost hundreds of
/// milliseconds. The slowest admitted file measured (round 6, `tests/image_worst_case.rs`) took
/// 0.67–0.68 s from header to prepared tensor.
pub const MAX_JPEG_SCAN_WORK: u64 = 1 << 27;

/// **The longest shortest-code a JPEG Huffman table may have**, in bits (critic review of
/// `f9e7a26e`, round 6): `zune-jpeg` 0.5.15's lookahead width (`huffman.rs` `HUFF_LOOKAHEAD`).
/// The decoder resolves a code of at most this many bits with one table lookup and a longer one
/// bit by bit (`bitstream.rs` `decode_huff!`). Once a scan's entropy-coded data runs out it reads
/// zero bits, which decode as the table's first code — a code of its shortest length — so a table
/// whose codes are all longer than the lookahead keeps every block of a scan of no data on the
/// slow path: a 335-byte file of such scans decoded in 0.9 s (release, the round-6 measurement).
/// The walk refuses a table that has codes but none within the lookahead; an empty table, which
/// decodes nothing, is not refused. Real encoders never write such a table: an encoder's code is
/// complete (Kraft sum 1) but for libjpeg's one reserved all-ones code point, and a complete code
/// of at most 257 code points all longer than 8 bits would sum to at most 257/512. The round-6
/// survey of 3,525 real files on the build machine and 1,203 libjpeg-turbo, `jpegtran`, FFmpeg
/// and Pillow re-encodes (baseline, optimised, progressive, grey, 4:4:4, restart) found no table
/// whose shortest code is longer than 3 bits.
pub const JPEG_HUFFMAN_LOOKAHEAD_BITS: u8 = 9;

/// The extended-XMP APP1 identifier. `zune-jpeg` 0.5.15 stores every segment that begins with it
/// (`headers.rs` `parse_app1`) and reassembles the set after every later header marker; detection
/// never needs XMP, so the walk refuses the segment and the decoder stores none.
const EXTENDED_XMP_IDENTIFIER: &[u8] = b"http://ns.adobe.com/xmp/extension/\0";

/// What the JPEG decoder may hold per APPn segment beyond the segment's bytes (critic review of
/// `a9a65652`, finding 2): an ICC chunk's 32-byte record in a doubling `Vec`, whose old and new
/// buffers are live together while it grows (three records a segment at worst).
const JPEG_BYTES_PER_APP_SEGMENT: u64 = 96;

/// What a PNG decoder may allocate for ancillary data besides its row buffers (`png`'s `Limits`):
/// text and ICC chunks are skipped, so this covers the output line buffer and the rest.
const PNG_ANCILLARY_BYTES: usize = 1 << 20;

/// Fixed decoder state allowance: Huffman and quantisation tables, component records, the inflate
/// state and its window, error text.
const DECODER_FIXED_BYTES: u64 = 512 << 10;

/// The two file formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    /// JPEG (JFIF or EXIF), baseline, extended sequential or progressive, Huffman-coded, 8-bit.
    Jpeg,
    /// PNG, any colour type and bit depth, interlaced or not.
    Png,
}

impl ImageFormat {
    /// The format's name in an answer: `jpeg` or `png`.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Jpeg => "jpeg",
            Self::Png => "png",
        }
    }

    /// The format a file's first bytes name, if any.
    #[must_use]
    pub fn sniff(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            Some(Self::Jpeg)
        } else if bytes.starts_with(&PNG_SIGNATURE) {
            Some(Self::Png)
        } else {
            None
        }
    }
}

/// A file refused before or while it is decoded, by rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageRefusal {
    /// The bytes are neither a JPEG nor a PNG file.
    NotAnImage,
    /// The file is longer than the limit.
    EncodedTooLarge {
        /// Its length.
        bytes: u64,
        /// The limit.
        limit: u64,
    },
    /// A side is zero or past the limit, or the area is past the limit.
    Extent {
        /// The stored width.
        width: u32,
        /// The stored height.
        height: u32,
    },
    /// A feature `image-decode` v1 does not decode (the rule names it).
    Unsupported(&'static str),
    /// The file breaks its format (the rule names where), or ends early.
    Malformed(&'static str),
    /// The allocator refused a buffer the caller had funded.
    Allocation {
        /// The buffer's length.
        bytes: u64,
    },
}

impl ImageRefusal {
    /// The rule's name, as an answer's refusal spells it.
    #[must_use]
    pub const fn rule(&self) -> &'static str {
        match self {
            Self::NotAnImage => "NotAnImage",
            Self::EncodedTooLarge { .. } => "EncodedTooLarge",
            Self::Extent { .. } => "ImageExtent",
            Self::Unsupported(_) => "ImageUnsupported",
            Self::Malformed(_) => "ImageMalformed",
            Self::Allocation { .. } => "ImageAllocation",
        }
    }
}

impl core::fmt::Display for ImageRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NotAnImage => f.write_str("the file is neither a JPEG nor a PNG image"),
            Self::EncodedTooLarge { bytes, limit } => {
                write!(f, "the file is {bytes} bytes; the limit is {limit}")
            }
            Self::Extent { width, height } => {
                write!(f, "a {width} x {height} image is outside the image limits")
            }
            Self::Unsupported(what) => write!(f, "unsupported image: {what}"),
            Self::Malformed(what) => write!(f, "malformed image: {what}"),
            Self::Allocation { bytes } => write!(f, "the host could not allocate {bytes} bytes"),
        }
    }
}

impl std::error::Error for ImageRefusal {}

/// The EXIF orientation, 1 to 8 (TIFF tag 274). An absent or out-of-range tag is 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Orientation(u8);

impl Orientation {
    /// Upright: the stored pixels are the displayed ones.
    pub const UPRIGHT: Self = Self(1);

    /// The tag's value, 1 to 8.
    #[must_use]
    pub const fn value(&self) -> u8 {
        self.0
    }

    /// Whether the displayed image is the stored one transposed (5 to 8).
    #[must_use]
    pub const fn transposes(&self) -> bool {
        self.0 >= 5
    }

    fn of(value: u16) -> Self {
        match value {
            1..=8 => Self(value as u8),
            _ => Self::UPRIGHT,
        }
    }
}

/// What the file's header says, read without allocating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageHeader {
    format: ImageFormat,
    width: u32,
    height: u32,
    orientation: Orientation,
    encoded: u64,
    shape: Shape,
}

/// The per-format facts the demand is computed from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Jpeg {
        components: u8,
        h_max: u8,
        v_max: u8,
        /// Progressive, or a sequential file whose first scan does not hold every component: the
        /// decoder keeps every coefficient of the image.
        whole_plane: bool,
        /// The bytes of every APPn and COM segment (the decoder copies EXIF, ICC and XMP).
        metadata: u64,
        /// How many APPn segments there are (the decoder keeps a record of some of them).
        app_segments: u32,
        /// The scans' declared decoding work, in coefficient visits ([`MAX_JPEG_SCAN_WORK`]).
        work: u64,
    },
    Png {
        /// Bytes per pixel the decoder writes after expansion and 16-bit stripping: 1 to 4.
        output_channels: u8,
        /// Bits per pixel as stored, for the row buffers.
        stored_bits: u8,
    },
}

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Positions [`next_scan_marker`] tests per block: one fixed width the compiler turns into vector
/// compares, with no early exit inside a block.
const MARKER_SCAN_BLOCK: usize = 32;

/// Whether a byte after `0xFF` makes the pair data inside a scan: a stuffed zero or a restart.
const fn continues_scan(follower: u8) -> bool {
    follower == 0x00 || follower & 0xF8 == 0xD0
}

/// **The first `0xFF` in entropy-coded `bytes` that may end the scan**: a stuffed zero
/// (`FF 00`) and a restart marker (`FF D0`–`FF D7`) are skipped here, without a turn of the header
/// walk each, exactly as the walk itself treats them inside a scan. An `0xFF` with no byte after
/// it is answered too, so the walk refuses the truncation as it always has.
///
/// The second byte of a skipped pair is never `0xFF`, so whether an `0xFF` ends the skip depends on
/// its own follower alone: position `i` stops it when `bytes[i]` is `0xFF` and `bytes[i + 1]` does
/// not continue the scan. Blocks of [`MARKER_SCAN_BLOCK`] positions test that against two views of
/// the bytes, one shifted by a byte, and only a block holding a stop is searched; dense stuffing
/// costs nothing extra (independent review, MEDIUM: restarting a block scan after every skipped
/// pair was 3.3 times slower than the byte walk on `12 FF 00` repeated). Measured
/// (`evidence/TF-P02-080/http-overhead-20261013`): the byte-at-a-time walk this replaces, one walk
/// turn per stuffed zero, took about 1.4 ms on a 3.2 MB progressive photograph's scans.
fn next_scan_marker(bytes: &[u8]) -> Option<usize> {
    let stops = |byte: u8, follower: u8| (byte == 0xFF) & !continues_scan(follower);
    // Positions with a follower are `0..len - 1`; the last byte, if `0xFF`, stops it (truncation).
    let followed = bytes.len().checked_sub(1)?;
    let (bytes_at, _) = bytes.get(..followed)?.as_chunks::<MARKER_SCAN_BLOCK>();
    let (followers, _) = bytes.get(1..)?.as_chunks::<MARKER_SCAN_BLOCK>();
    for (block, (here, next)) in bytes_at.iter().zip(followers).enumerate() {
        let stop = here.iter().zip(next).fold(false, |stop, (byte, follower)| {
            stop | stops(*byte, *follower)
        });
        if stop {
            return here
                .iter()
                .zip(next)
                .position(|(byte, follower)| stops(*byte, *follower))
                .map(|offset| block * MARKER_SCAN_BLOCK + offset);
        }
    }
    (bytes_at.len() * MARKER_SCAN_BLOCK..bytes.len()).find(|&at| {
        bytes.get(at) == Some(&0xFF) && !bytes.get(at + 1).is_some_and(|f| continues_scan(*f))
    })
}

fn read_u16_be(bytes: &[u8], at: usize) -> Option<u16> {
    let pair = bytes.get(at..at.checked_add(2)?)?;
    Some(u16::from_be_bytes([*pair.first()?, *pair.get(1)?]))
}

fn read_u32_be(bytes: &[u8], at: usize) -> Option<u32> {
    let quad = bytes.get(at..at.checked_add(4)?)?;
    let mut word = [0_u8; 4];
    word.copy_from_slice(quad);
    Some(u32::from_be_bytes(word))
}

/// The orientation in a TIFF structure (an EXIF payload after its `Exif\0\0` prefix): IFD0's tag
/// 274, a SHORT. Anything unreadable is upright: orientation is a display hint, not a reason to
/// refuse a photograph. Allocates nothing.
fn tiff_orientation(tiff: &[u8]) -> Orientation {
    let tiff = tiff.strip_prefix(b"Exif\0\0").unwrap_or(tiff);
    let little = match tiff.get(..4) {
        Some([b'I', b'I', 42, 0]) => true,
        Some([b'M', b'M', 0, 42]) => false,
        _ => return Orientation::UPRIGHT,
    };
    let u16_at = |at: usize| {
        let pair = tiff.get(at..at.checked_add(2)?)?;
        let pair = [*pair.first()?, *pair.get(1)?];
        Some(if little {
            u16::from_le_bytes(pair)
        } else {
            u16::from_be_bytes(pair)
        })
    };
    let u32_at = |at: usize| {
        let quad = tiff.get(at..at.checked_add(4)?)?;
        let mut word = [0_u8; 4];
        word.copy_from_slice(quad);
        Some(if little {
            u32::from_le_bytes(word)
        } else {
            u32::from_be_bytes(word)
        })
    };
    let found = (|| {
        let ifd = usize::try_from(u32_at(4)?).ok()?;
        let count = usize::from(u16_at(ifd)?);
        (0..count).find_map(|entry| {
            let at = ifd.checked_add(2)?.checked_add(entry.checked_mul(12)?)?;
            // Tag 274 (Orientation), type 3 (SHORT), count 1: the value is the first SHORT of the
            // value field.
            (u16_at(at)? == 274 && u16_at(at + 2)? == 3 && u32_at(at + 4)? == 1)
                .then(|| u16_at(at + 8))
                .flatten()
        })
    })();
    found.map_or(Orientation::UPRIGHT, Orientation::of)
}

impl ImageHeader {
    /// Reads a file's header and checks it against `limits`, allocating nothing.
    ///
    /// # Errors
    /// `EncodedTooLarge`; `NotAnImage`; `Extent` for a zero side, a side past the limit or an area
    /// past the limit (stored, so the upright image is bounded too); `Unsupported` for a coding
    /// process, precision or colour model v1 does not decode; `Malformed` for a structure that
    /// breaks the format before its pixels.
    pub fn read(bytes: &[u8], limits: &ImageLimits) -> Result<Self, ImageRefusal> {
        let encoded = bytes.len() as u64;
        if encoded > limits.max_encoded_bytes {
            return Err(ImageRefusal::EncodedTooLarge {
                bytes: encoded,
                limit: limits.max_encoded_bytes,
            });
        }
        let header = match ImageFormat::sniff(bytes) {
            Some(ImageFormat::Jpeg) => jpeg_header(bytes)?,
            Some(ImageFormat::Png) => png_header(bytes)?,
            None => return Err(ImageRefusal::NotAnImage),
        };
        let pixels = u64::from(header.width) * u64::from(header.height);
        if header.width == 0
            || header.height == 0
            || header.width > limits.max_side
            || header.height > limits.max_side
            || pixels > limits.max_pixels
        {
            return Err(ImageRefusal::Extent {
                width: header.width,
                height: header.height,
            });
        }
        // After the extent, so an oversized frame is refused as one, not as work.
        if let Shape::Jpeg { work, .. } = header.shape
            && work > MAX_JPEG_SCAN_WORK
        {
            return Err(ImageRefusal::Unsupported(
                "a JPEG whose scans exceed the decoding work bound",
            ));
        }
        Ok(header)
    }

    /// The file's format.
    #[must_use]
    pub const fn format(&self) -> ImageFormat {
        self.format
    }

    /// Whether this header is of a JPEG and was read from exactly `bytes`' length.
    pub(crate) fn is_jpeg_of(&self, bytes: &[u8]) -> bool {
        self.format == ImageFormat::Jpeg && self.encoded == bytes.len() as u64
    }

    /// The stored width and height.
    #[must_use]
    pub const fn stored(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The EXIF orientation that [`decode_rgb`] applies.
    #[must_use]
    pub const fn orientation(&self) -> Orientation {
        self.orientation
    }

    /// The number of APPn segments the JPEG walk counted (COM excluded), or `None` for a PNG.
    /// Exposed for the zune-equivalence control (S4d part 2c round 3): the walk must count every
    /// APPn segment the pinned decoder would parse, so the metadata cap cannot be bypassed.
    #[must_use]
    pub const fn app_segments(&self) -> Option<u32> {
        match self.shape {
            Shape::Jpeg { app_segments, .. } => Some(app_segments),
            Shape::Png { .. } => None,
        }
    }

    /// The JPEG scans' declared decoding work in coefficient visits ([`MAX_JPEG_SCAN_WORK`]), or
    /// `None` for a PNG. Exposed for the work-bound controls (S4d part 2c round 5).
    #[must_use]
    pub const fn scan_work(&self) -> Option<u64> {
        match self.shape {
            Shape::Jpeg { work, .. } => Some(work),
            Shape::Png { .. } => None,
        }
    }

    /// The displayed width and height: the stored ones, swapped by orientations 5 to 8. Answers
    /// are in these pixels.
    #[must_use]
    pub const fn upright(&self) -> (u32, u32) {
        if self.orientation.transposes() {
            (self.height, self.width)
        } else {
            (self.width, self.height)
        }
    }

    /// **Every byte [`decode_rgb`] may hold at once**, computed from the header alone: the
    /// `rgb8` output, the decoder's own buffers, the metadata copies, the orientation copy and a
    /// fixed state allowance. The caller reserves it before the call.
    #[must_use]
    pub fn decode_demand(&self) -> u64 {
        let (w, h) = (u64::from(self.width), u64::from(self.height));
        let rgb = 3 * w * h;
        let orientation = if self.orientation == Orientation::UPRIGHT {
            0
        } else {
            rgb
        };
        let decoder = match self.shape {
            Shape::Jpeg {
                metadata,
                app_segments,
                ..
            } => {
                // EXIF, ICC chunks and extended XMP are copied out of their segments, and the
                // XMP pieces are joined once more; each APPn segment may also hold a record.
                self.jpeg_decoder_bytes(false)
                    + 3 * metadata
                    + JPEG_BYTES_PER_APP_SEGMENT * u64::from(app_segments)
            }
            Shape::Png {
                output_channels,
                stored_bits,
            } => {
                // The decoder writes `output_channels` bytes a pixel; the buffer also holds the
                // `rgb8` result written over it in place.
                let native = u64::from(output_channels) * w * h;
                let buffer = native.max(rgb);
                // The stored row with its filter byte; the decoder's unfiltering window keeps a
                // few rows and at least 128 KiB, the previous row and the line buffer.
                let row = (w * u64::from(stored_bits)).div_ceil(8) + 1;
                (buffer - rgb) + 16 * row + (512 << 10) + PNG_ANCILLARY_BYTES as u64
            }
        };
        rgb + orientation + decoder + DECODER_FIXED_BYTES
    }
}

impl ImageHeader {
    /// **The JPEG decoder's own buffers** for this header (zero for a PNG): the coefficient planes
    /// of a progressive or multi-scan file, and the larger of the one-thread decoder's band
    /// allowance and its participants' scratch (slice C). `fused`: the output stage also keeps a
    /// converted row of its own, one thread's and each participant's (slice D).
    fn jpeg_decoder_bytes(&self, fused: bool) -> u64 {
        let Shape::Jpeg {
            components,
            h_max,
            v_max,
            whole_plane,
            ..
        } = self.shape
        else {
            return 0;
        };
        let (w, h) = (u64::from(self.width), u64::from(self.height));
        let n = u64::from(components);
        // The MCU-aligned luma plane bounds every component's plane.
        let aligned_w = w.div_ceil(8 * u64::from(h_max)) * 8 * u64::from(h_max);
        let aligned_h = h.div_ceil(8 * u64::from(v_max)) * 8 * u64::from(v_max);
        // Every coefficient as `i16`, when the decoder keeps the whole image's.
        let planes = if whole_plane {
            2 * n * aligned_w * aligned_h
        } else {
            0
        };
        // An MCU row of coefficients, the upsampling rows and their scratch, per component: at
        // most 128 `i16` per aligned column per vertical sample. A decode on several participants
        // (slice C) holds no such row but each participant's scratch instead, funded for the most
        // participants a lease grants.
        let mut rows = 256 * n * aligned_w * u64::from(v_max);
        let mut parallel =
            crate::jpeg::scratch_bound(n, u64::from(h_max), u64::from(v_max), aligned_w);
        if fused {
            rows += 3 * w;
            parallel += crate::jpeg::own_rows_bound(w);
        }
        planes + rows.max(parallel)
    }

    /// **Every byte [`ImageInput::decode`] may hold at once for `profile`**, from the header and
    /// the profile alone (TF-P02-080 slice D). A JPEG is decoded fused: the decoder's own buffers
    /// with its converted rows, the fused plan and the compact rows the resize reads, a fixed state
    /// allowance — no `rgb8` image, no orientation copy and no metadata copies (the project-owned
    /// decoder keeps none). A PNG is decoded whole: [`Self::decode_demand`].
    #[must_use]
    pub fn input_demand(&self, profile: &crate::profile::Profile) -> u64 {
        match self.format {
            ImageFormat::Png => self.decode_demand(),
            ImageFormat::Jpeg => {
                let plan = crate::jpeg::FusedShape::of(self, profile)
                    .map_or(0, |(shape, _)| shape.plan_bytes() + shape.rows_bytes());
                self.jpeg_decoder_bytes(true) + plan + DECODER_FIXED_BYTES
            }
        }
    }

    /// **Every byte [`ImageInput::prepare`] may hold at once beside the decoded input** for
    /// `profile`: a fused JPEG's tensor and band rows (the fused shape), or the
    /// profile's [`crate::profile::Profile::prepare_demand`] of a PNG's upright frame.
    #[must_use]
    pub fn input_prepare_demand(&self, profile: &crate::profile::Profile) -> u64 {
        match self.format {
            ImageFormat::Png => {
                let (w, h) = self.upright();
                profile.prepare_demand(crate::frame::FrameFormat::Rgb8, w, h)
            }
            ImageFormat::Jpeg => crate::jpeg::FusedShape::of(self, profile)
                .map_or(0, |(shape, _)| shape.finish_bytes()),
        }
    }
}

/// **Why a file could not be made into a profile's input**: the file (its header or its decode),
/// or the profile's input half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputRefusal {
    /// The file.
    Image(ImageRefusal),
    /// The profile's input half.
    Processor(crate::refusal::TensorProcessorRefusal),
}

impl core::fmt::Display for InputRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Image(refusal) => write!(f, "{refusal}"),
            Self::Processor(refusal) => write!(f, "{}", refusal.rule()),
        }
    }
}

impl std::error::Error for InputRefusal {}

/// **A file decoded for one profile** (TF-P02-080 slice D): a JPEG as the rows the profile's resize
/// reads (decoded fused, no `rgb8` image), a PNG as its upright `rgb8` frame. Both are prepared by
/// [`ImageInput::prepare`] into the same bits as `profile.prepare` of the upright decode.
#[derive(Debug)]
pub struct ImageInput {
    input: Input,
}

// One value per request, moved a few times: boxing the larger variant would cost an allocation
// for nothing.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
enum Input {
    Jpeg(crate::jpeg::FusedImage),
    Frame(DecodedImage),
}

impl ImageInput {
    /// **Decodes `bytes`, whose header walk read `header`, for `profile`**, on the process-wide CPU
    /// pool (`tenta-cpu-simd`): a JPEG fused on a lease in flight, widened for its parallel phase;
    /// a PNG whole, then oriented. The caller has reserved [`ImageHeader::input_demand`]; nothing
    /// here allocates past it.
    ///
    /// # Errors
    /// The file's refusals ([`decode_rgb`]'s); the profile's refusal of a format it does not take.
    pub fn decode(
        bytes: &[u8],
        header: &ImageHeader,
        profile: &crate::profile::Profile,
    ) -> Result<ImageInput, InputRefusal> {
        let input = match header.format {
            ImageFormat::Jpeg => {
                let mut lease = tenta_cpu_simd::WorkerPool::global().lease(1);
                Input::Jpeg(crate::jpeg::decode_pooled(
                    bytes,
                    header,
                    profile,
                    tenta_cpu_simd::Isa::configured(),
                    &mut lease,
                )?)
            }
            ImageFormat::Png => {
                Input::Frame(decode_rgb(bytes, header).map_err(InputRefusal::Image)?)
            }
        };
        Ok(ImageInput { input })
    }

    /// [`ImageInput::decode`] on `lease`'s participants as it is, kernels at `isa`'s level (tests
    /// and measurements choose the lease): every participant count decodes the same.
    ///
    /// # Errors
    /// As [`ImageInput::decode`].
    pub fn decode_leased(
        bytes: &[u8],
        header: &ImageHeader,
        profile: &crate::profile::Profile,
        isa: tenta_cpu_simd::Isa,
        lease: &mut tenta_cpu_simd::Lease<'_>,
    ) -> Result<ImageInput, InputRefusal> {
        let input = match header.format {
            ImageFormat::Jpeg => Input::Jpeg(crate::jpeg::FusedImage::decode_leased(
                bytes, header, profile, isa, lease,
            )?),
            ImageFormat::Png => {
                Input::Frame(decode_rgb(bytes, header).map_err(InputRefusal::Image)?)
            }
        };
        Ok(ImageInput { input })
    }

    /// The upright frame's width and height.
    #[must_use]
    pub fn upright(&self) -> (u32, u32) {
        match &self.input {
            Input::Jpeg(image) => image.upright(),
            Input::Frame(image) => (image.width, image.height),
        }
    }

    /// [`ImageInput::prepare`] on `lease`'s participants as it is, kernels at `isa`'s level (tests
    /// and measurements choose the lease): every participant count gives the same bits.
    ///
    /// # Errors
    /// As [`ImageInput::prepare`].
    pub fn prepare_leased(
        self,
        profile: &crate::profile::Profile,
        element: crate::normalise::InputElement,
        isa: tenta_cpu_simd::Isa,
        lease: &mut tenta_cpu_simd::Lease<'_>,
    ) -> Result<crate::profile::Prepared, crate::refusal::TensorProcessorRefusal> {
        match self.input {
            Input::Jpeg(image) => image.finish(element, Some(lease)),
            Input::Frame(image) => {
                let frame = crate::frame::Frame::new(
                    crate::frame::FrameFormat::Rgb8,
                    image.width,
                    image.height,
                    &image.rgb,
                )?;
                profile.prepare_leased(&frame, element, isa, lease)
            }
        }
    }

    /// **The profile's input tensor**, its elements as `element` (the normalised value, or the
    /// canvas byte for a graph loaded with a byte input), on the process-wide CPU pool (a lease of
    /// the participants the canvas asks for, granted fewer under load). The caller has reserved
    /// [`ImageHeader::input_prepare_demand`] beside the decoded input.
    ///
    /// # Errors
    /// The profile's refusals of its input.
    pub fn prepare(
        self,
        profile: &crate::profile::Profile,
        element: crate::normalise::InputElement,
    ) -> Result<crate::profile::Prepared, crate::refusal::TensorProcessorRefusal> {
        let pool = tenta_cpu_simd::WorkerPool::global();
        match self.input {
            Input::Jpeg(image) => {
                let mut lease = pool.lease(1);
                crate::jpeg::finish_pooled(image, profile, element, &mut lease)
            }
            Input::Frame(image) => {
                let frame = crate::frame::Frame::new(
                    crate::frame::FrameFormat::Rgb8,
                    image.width,
                    image.height,
                    &image.rgb,
                )?;
                profile.prepare_pooled(&frame, element, pool)
            }
        }
    }
}

/// The JPEG marker walk: SOI, then segments to the SOF, every scan header after it, to EOI. The
/// entropy-coded data between markers is skipped by [`next_scan_marker`] (`FF 00` is data,
/// `FF D0`–`D7` are restarts). Allocates nothing.
fn jpeg_header(bytes: &[u8]) -> Result<ImageHeader, ImageRefusal> {
    let truncated = ImageRefusal::Malformed("the JPEG ends before its image");
    let mut at = 2_usize;
    let mut frame: Option<JpegFrame> = None;
    let mut progressive = false;
    let mut first_scan_components: Option<u8> = None;
    let mut scans = 0_u32;
    let mut metadata = 0_u64;
    let (mut metadata_segments, mut app_segments) = (0_u32, 0_u32);
    let mut segments = 0_u32;
    let mut huffman_tables = 0_u32;
    let mut work = 0_u64;
    let mut orientation = None;
    let mut in_scan = false;
    loop {
        // The next marker: in a scan, skip entropy-coded bytes; between segments, only fill.
        if in_scan {
            // Entropy-coded data, stuffed zeros and restarts (data, as the match below reads
            // them), up to the next 0xFF that is none of them, in one call however dense the
            // stuffing (independent review, MEDIUM: a scan of `FF 00` pairs took a walk turn each).
            let rest = bytes.get(at..).unwrap_or_default();
            at += next_scan_marker(rest).ok_or(truncated)?;
        }
        let byte = *bytes.get(at).ok_or(truncated)?;
        if byte != 0xFF {
            return Err(ImageRefusal::Malformed(
                "a JPEG segment is not followed by a marker",
            ));
        }
        let marker = *bytes.get(at + 1).ok_or(truncated)?;
        match marker {
            // Fill byte: the marker follows.
            0xFF => {
                at += 1;
                continue;
            }
            // Stuffed zero or restart: entropy-coded data.
            0x00 | 0xD0..=0xD7 if in_scan => {
                at += 2;
                continue;
            }
            0x00 | 0xD0..=0xD7 | 0x01 => {
                return Err(ImageRefusal::Malformed("a JPEG data marker outside a scan"));
            }
            0xD9 => break,
            0xD8 => return Err(ImageRefusal::Malformed("a second JPEG start of image")),
            _ => {}
        }
        in_scan = false;
        let length = usize::from(read_u16_be(bytes, at + 2).ok_or(truncated)?);
        if length < 2 {
            return Err(ImageRefusal::Malformed(
                "a JPEG segment shorter than its length",
            ));
        }
        let body = bytes.get(at + 4..at + 2 + length).ok_or(truncated)?;
        // Every segment of the file is bounded, wherever it stands, not only the APPn/COM the
        // metadata cap counts: the decoder does per-marker work after each header marker and
        // parses every marker between progressive scans.
        segments += 1;
        if segments > MAX_JPEG_SEGMENTS {
            return Err(ImageRefusal::Unsupported(
                "a JPEG of more than 4,096 marker segments",
            ));
        }
        match marker {
            0xC0..=0xC2 => {
                if frame.is_some() {
                    return Err(ImageRefusal::Malformed("a second JPEG frame header"));
                }
                progressive = marker == 0xC2;
                frame = Some(jpeg_frame(body)?);
            }
            0xC3 | 0xC5..=0xC7 | 0xCB | 0xCD..=0xCF => {
                return Err(ImageRefusal::Unsupported(
                    "a lossless or hierarchical JPEG coding process",
                ));
            }
            0xC9 | 0xCA => {
                return Err(ImageRefusal::Unsupported("arithmetic-coded JPEG"));
            }
            0xC4 => {
                // The tables the decoder builds, walked as it walks them (`headers.rs`
                // `parse_huffman`): while more than 16 bytes remain, a class/slot byte, 16 counts
                // and their symbols. A table whose symbols overrun the segment stops the walk
                // here and the decoder refuses it.
                let mut rest = body;
                while rest.len() > 16 {
                    huffman_tables += 1;
                    if huffman_tables > MAX_JPEG_HUFFMAN_TABLES {
                        return Err(ImageRefusal::Unsupported(
                            "a JPEG of more than 2,048 Huffman tables",
                        ));
                    }
                    let counts = rest.get(1..17).unwrap_or_default();
                    let symbols: usize = counts.iter().map(|count| usize::from(*count)).sum();
                    // `counts[l - 1]` is the number of codes of `l` bits; a table with codes but
                    // none of them within the decoder's lookahead decodes every symbol, and the
                    // zero bits it reads past the end of a scan's data, through its slow path.
                    let lookahead = usize::from(JPEG_HUFFMAN_LOOKAHEAD_BITS);
                    if symbols > 0 && counts.iter().take(lookahead).all(|count| *count == 0) {
                        return Err(ImageRefusal::Unsupported(
                            "a JPEG Huffman table whose shortest code is longer than 9 bits",
                        ));
                    }
                    rest = rest.get(17 + symbols..).unwrap_or_default();
                }
            }
            0xDA => {
                let Some(frame) = frame else {
                    return Err(ImageRefusal::Malformed(
                        "a JPEG scan before its frame header",
                    ));
                };
                let components = frame.components;
                scans += 1;
                if scans > MAX_JPEG_SCANS {
                    return Err(ImageRefusal::Unsupported("a JPEG of more than 256 scans"));
                }
                let in_this = *body.first().ok_or(truncated)?;
                if in_this == 0 || in_this > components {
                    return Err(ImageRefusal::Malformed("a JPEG scan's component count"));
                }
                first_scan_components.get_or_insert(in_this);
                work = work.saturating_add(scan_work(body, &frame, progressive)?);
                in_scan = true;
            }
            0xE0..=0xEF | 0xFE => {
                // The walk must consume each segment exactly as `zune-jpeg` 0.5.15 does, so a
                // crafted length the decoder reads past cannot desynchronise the two and hide
                // metadata segments from this count. Its APP0 handler (`decoder.rs`
                // `parse_marker_inner`, `Marker::APP(0)`) reads a 5-byte identifier whenever the
                // declared length is above 5 and only then subtracts it, so a length of exactly 6
                // (a 4-byte body) makes it read one byte past the segment; every other length and
                // every other marker handler consume the declared body exactly (audited in the
                // S4d part 2c round 3 note). A real JFIF or JFXX APP0 is at least 16 bytes, so
                // refusing a short one below the decoder's 7-byte read costs nothing.
                if marker == 0xE0 && length < 7 {
                    return Err(ImageRefusal::Malformed(
                        "a JPEG APP0 segment shorter than the decoder's fixed read",
                    ));
                }
                // Refuse extended-XMP APP1 outright: the decoder keeps every such piece and
                // re-sorts the set after every later header marker, which detection never needs.
                // With none stored the decoder skips that per-marker pass entirely.
                if marker == 0xE1 && body.starts_with(EXTENDED_XMP_IDENTIFIER) {
                    return Err(ImageRefusal::Unsupported("a JPEG extended-XMP segment"));
                }
                metadata_segments += 1;
                if metadata_segments > MAX_JPEG_METADATA_SEGMENTS {
                    return Err(ImageRefusal::Unsupported(
                        "a JPEG of more than 1,024 metadata segments",
                    ));
                }
                app_segments += u32::from(marker != 0xFE);
                metadata += length as u64;
                // The first EXIF segment names the orientation, as Pillow and browsers read it.
                if marker == 0xE1 && orientation.is_none() && body.starts_with(b"Exif\0\0") {
                    orientation = Some(tiff_orientation(body));
                }
            }
            _ => {}
        }
        at += 2 + length;
    }
    let JpegFrame {
        width,
        height,
        components,
        h_max,
        v_max,
        ..
    } = frame.ok_or(ImageRefusal::Malformed("a JPEG without a frame header"))?;
    let first = first_scan_components.ok_or(ImageRefusal::Malformed("a JPEG without a scan"))?;
    Ok(ImageHeader {
        format: ImageFormat::Jpeg,
        width,
        height,
        orientation: orientation.unwrap_or(Orientation::UPRIGHT),
        encoded: bytes.len() as u64,
        shape: Shape::Jpeg {
            components,
            h_max,
            v_max,
            whole_plane: progressive || first < components,
            metadata,
            app_segments,
            work,
        },
    })
}

/// What a JPEG frame header says.
#[derive(Clone, Copy, Debug)]
struct JpegFrame {
    width: u32,
    height: u32,
    components: u8,
    h_max: u8,
    v_max: u8,
    /// Each component's identifier and sampling factors `(id, h, v)`, `components` of them.
    sampling: [(u8, u8, u8); 3],
}

impl JpegFrame {
    /// The blocks of component `index` in the MCU-aligned image: every scan of it visits at most
    /// these.
    fn blocks(&self, index: usize) -> u64 {
        let (_, h, v) = self.sampling.get(index).copied().unwrap_or_default();
        let mcu_x = self.width.div_ceil(8 * u32::from(self.h_max));
        let mcu_y = self.height.div_ceil(8 * u32::from(self.v_max));
        u64::from(mcu_x) * u64::from(h) * u64::from(mcu_y) * u64::from(v)
    }
}

/// A SOF0–SOF2 body: precision 8, height, width, then one or three components with sampling
/// factors 1 to 4.
fn jpeg_frame(body: &[u8]) -> Result<JpegFrame, ImageRefusal> {
    let short = ImageRefusal::Malformed("a short JPEG frame header");
    let precision = *body.first().ok_or(short)?;
    if precision != 8 {
        return Err(ImageRefusal::Unsupported(
            "a JPEG sample precision other than 8 bits",
        ));
    }
    let height = u32::from(read_u16_be(body, 1).ok_or(short)?);
    let width = u32::from(read_u16_be(body, 3).ok_or(short)?);
    let components = *body.get(5).ok_or(short)?;
    match components {
        1 | 3 => {}
        4 => return Err(ImageRefusal::Unsupported("a CMYK or YCCK JPEG")),
        _ => {
            return Err(ImageRefusal::Unsupported(
                "a JPEG of 2 or more than 4 components",
            ));
        }
    }
    if body.len() != 6 + 3 * usize::from(components) {
        return Err(ImageRefusal::Malformed("a JPEG frame header's length"));
    }
    let (mut h_max, mut v_max) = (1_u8, 1_u8);
    let mut sampling = [(0_u8, 0_u8, 0_u8); 3];
    for (component, slot) in body
        .get(6..)
        .unwrap_or_default()
        .as_chunks::<3>()
        .0
        .iter()
        .zip(sampling.iter_mut())
    {
        let id = *component.first().ok_or(short)?;
        let factors = *component.get(1).ok_or(short)?;
        let (h, v) = (factors >> 4, factors & 0x0F);
        if !(1..=4).contains(&h) || !(1..=4).contains(&v) {
            return Err(ImageRefusal::Malformed("a JPEG sampling factor"));
        }
        h_max = h_max.max(h);
        v_max = v_max.max(v);
        *slot = (id, h, v);
    }
    Ok(JpegFrame {
        width,
        height,
        components,
        h_max,
        v_max,
        sampling,
    })
}

/// A scan's declared decoding work ([`MAX_JPEG_SCAN_WORK`]): `Σ blocks(c) · (2 + band)` over the
/// components its SOS body names, with `band = Se − Ss + 1`, or 64 for a sequential frame (whose
/// scans decode every coefficient whatever they declare).
fn scan_work(body: &[u8], frame: &JpegFrame, progressive: bool) -> Result<u64, ImageRefusal> {
    let short = ImageRefusal::Malformed("a short JPEG scan header");
    let count = usize::from(*body.first().ok_or(short)?);
    let selection = 1 + 2 * count;
    let ss = *body.get(selection).ok_or(short)?;
    let se = *body.get(selection + 1).ok_or(short)?;
    if se < ss || se > 63 {
        return Err(ImageRefusal::Malformed("a JPEG scan's spectral selection"));
    }
    let band = if progressive {
        u64::from(se - ss) + 1
    } else {
        64
    };
    let mut work = 0_u64;
    for selector in body
        .get(1..selection)
        .unwrap_or_default()
        .as_chunks::<2>()
        .0
    {
        let id = *selector.first().ok_or(short)?;
        let index = frame
            .sampling
            .iter()
            .take(usize::from(frame.components))
            .position(|(component, ..)| *component == id)
            .ok_or(ImageRefusal::Malformed(
                "a JPEG scan names a component its frame lacks",
            ))?;
        work = work.saturating_add(frame.blocks(index).saturating_mul(2 + band));
    }
    Ok(work)
}

/// The PNG chunk walk: the signature, IHDR first, then chunk headers to the first IDAT (an eXIf
/// chunk before it gives the orientation). Allocates nothing.
fn png_header(bytes: &[u8]) -> Result<ImageHeader, ImageRefusal> {
    let truncated = ImageRefusal::Malformed("the PNG ends before its image data");
    let ihdr = bytes.get(8..33).ok_or(truncated)?;
    if read_u32_be(ihdr, 0) != Some(13) || ihdr.get(4..8) != Some(b"IHDR") {
        return Err(ImageRefusal::Malformed(
            "a PNG whose first chunk is not IHDR",
        ));
    }
    let width = read_u32_be(ihdr, 8).ok_or(truncated)?;
    let height = read_u32_be(ihdr, 12).ok_or(truncated)?;
    let depth = *ihdr.get(16).ok_or(truncated)?;
    let colour = *ihdr.get(17).ok_or(truncated)?;
    // Samples per pixel as stored, and the legal depths of each colour type (PNG §11.2.2).
    let (samples, legal): (u8, &[u8]) = match colour {
        0 => (1, &[1, 2, 4, 8, 16]),
        2 => (3, &[8, 16]),
        3 => (1, &[1, 2, 4, 8]),
        4 => (2, &[8, 16]),
        6 => (4, &[8, 16]),
        _ => return Err(ImageRefusal::Malformed("a PNG colour type")),
    };
    if !legal.contains(&depth) {
        return Err(ImageRefusal::Malformed(
            "a PNG bit depth for its colour type",
        ));
    }
    if ihdr.get(18..20) != Some(&[0, 0][..]) {
        return Err(ImageRefusal::Malformed(
            "a PNG compression or filter method",
        ));
    }
    if *ihdr.get(20).ok_or(truncated)? > 1 {
        return Err(ImageRefusal::Malformed("a PNG interlace method"));
    }
    let mut orientation = Orientation::UPRIGHT;
    let mut transparency = false;
    let mut at = 33_usize;
    loop {
        let length = read_u32_be(bytes, at).ok_or(truncated)? as usize;
        let kind = bytes.get(at + 4..at + 8).ok_or(truncated)?;
        if kind == b"IDAT" {
            break;
        }
        if kind == b"IEND" {
            return Err(ImageRefusal::Malformed("a PNG without image data"));
        }
        let data = bytes
            .get(at + 8..at.checked_add(8 + length).ok_or(truncated)?)
            .ok_or(truncated)?;
        if kind == b"eXIf" {
            orientation = tiff_orientation(data);
        }
        if kind == b"tRNS" {
            transparency = true;
        }
        at = at
            .checked_add(12)
            .and_then(|a| a.checked_add(length))
            .ok_or(truncated)?;
    }
    // After `EXPAND | STRIP_16`: grey 1, grey + alpha 2, RGB 3, RGBA 4; a palette expands to
    // RGB; a tRNS chunk (legal on grey, RGB and palettes) adds an alpha channel.
    let output_channels = match colour {
        0 => 1 + u8::from(transparency),
        2 | 3 => 3 + u8::from(transparency),
        4 => 2,
        _ => 4,
    };
    Ok(ImageHeader {
        format: ImageFormat::Png,
        width,
        height,
        orientation,
        encoded: bytes.len() as u64,
        shape: Shape::Png {
            output_channels,
            stored_bits: samples * depth,
        },
    })
}

/// A decoded image: packed `rgb8`, upright.
#[derive(Debug, PartialEq, Eq)]
pub struct DecodedImage {
    /// `3 · width · height` bytes, rows top to bottom, R G B.
    pub rgb: Vec<u8>,
    /// The displayed width.
    pub width: u32,
    /// The displayed height.
    pub height: u32,
}

fn allocate(bytes: usize) -> Result<Vec<u8>, ImageRefusal> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(bytes)
        .map_err(|_| ImageRefusal::Allocation {
            bytes: bytes as u64,
        })?;
    buffer.resize(bytes, 0);
    Ok(buffer)
}

/// **Decodes a file whose header was read into upright packed `rgb8`.** The caller has reserved
/// [`ImageHeader::decode_demand`]; nothing here allocates past it.
///
/// # Errors
/// `Malformed` for a file the decoder refuses (a corrupt scan or IDAT, a bad checksum, a
/// structure past the header); `Unsupported` for a feature only the decoder detects (a JPEG
/// sampling configuration outside the v1 family, annex §E.2); `Allocation` when the allocator
/// refuses a funded buffer.
pub fn decode_rgb(bytes: &[u8], header: &ImageHeader) -> Result<DecodedImage, ImageRefusal> {
    if header.encoded != bytes.len() as u64 {
        return Err(ImageRefusal::Malformed(
            "not the file this header was read from",
        ));
    }
    let (width, height) = header.stored();
    let rgb = match header.format {
        ImageFormat::Jpeg => decode_jpeg(bytes, width, height)?,
        ImageFormat::Png => decode_png(bytes, width, height)?,
    };
    orient(rgb, width, height, header.orientation)
}

fn decode_jpeg(bytes: &[u8], width: u32, height: u32) -> Result<Vec<u8>, ImageRefusal> {
    crate::jpeg::decode_rgb(bytes, width, height).map_err(ImageRefusal::from)
}

fn decode_png(bytes: &[u8], width: u32, height: u32) -> Result<Vec<u8>, ImageRefusal> {
    use png::{BitDepth, ColorType, Decoder, Limits, Transformations};
    let refused = |error: png::DecodingError| match error {
        png::DecodingError::LimitsExceeded => {
            ImageRefusal::Unsupported("a PNG whose ancillary data exceeds its limit")
        }
        _ => ImageRefusal::Malformed("the PNG decoder refused the file"),
    };
    let mut decoder = Decoder::new_with_limits(
        Cursor::new(bytes),
        Limits {
            bytes: PNG_ANCILLARY_BYTES,
        },
    );
    decoder.set_transformations(Transformations::EXPAND | Transformations::STRIP_16);
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    let mut reader = decoder.read_info().map_err(refused)?;
    let info = reader.info();
    if (info.width, info.height) != (width, height) {
        return Err(ImageRefusal::Malformed("the PNG's header"));
    }
    let (colour, depth) = reader.output_color_type();
    let channels: usize = match (colour, depth) {
        (ColorType::Grayscale, BitDepth::Eight) => 1,
        (ColorType::GrayscaleAlpha, BitDepth::Eight) => 2,
        (ColorType::Rgb, BitDepth::Eight) => 3,
        (ColorType::Rgba, BitDepth::Eight) => 4,
        _ => return Err(ImageRefusal::Unsupported("a PNG output colour type")),
    };
    let pixels = width as usize * height as usize;
    let native = channels * pixels;
    if reader.output_buffer_size() != Some(native) {
        return Err(ImageRefusal::Malformed("the PNG's output size"));
    }
    let rgb_length = 3 * pixels;
    let mut buffer = allocate(native.max(rgb_length))?;
    let frame = buffer
        .get_mut(..native)
        .ok_or(ImageRefusal::Malformed("the PNG's output size"))?;
    reader.next_frame(frame).map_err(refused)?;
    to_rgb_in_place(&mut buffer, channels, pixels)?;
    buffer.truncate(rgb_length);
    Ok(buffer)
}

/// Rewrites `pixels` packed pixels of `channels` bytes (grey, grey + alpha, RGB, RGBA) as packed
/// `rgb8` in the same buffer, which holds at least `3 · pixels` bytes. Grey is replicated; alpha
/// is dropped. Narrowing (RGBA) runs forward, widening (grey) backward, so no source byte is
/// overwritten before it is read.
fn to_rgb_in_place(buffer: &mut [u8], channels: usize, pixels: usize) -> Result<(), ImageRefusal> {
    let short = ImageRefusal::Malformed("the PNG's output size");
    match channels {
        3 => Ok(()),
        4 => {
            for i in 0..pixels {
                buffer.copy_within(4 * i..4 * i + 3, 3 * i);
            }
            Ok(())
        }
        1 | 2 => {
            for i in (0..pixels).rev() {
                let grey = *buffer.get(channels * i).ok_or(short)?;
                buffer.get_mut(3 * i..3 * i + 3).ok_or(short)?.fill(grey);
            }
            Ok(())
        }
        _ => Err(short),
    }
}

/// Applies the EXIF orientation: the displayed image from the stored one (TIFF 6.0, tag 274).
fn orient(
    stored: Vec<u8>,
    width: u32,
    height: u32,
    orientation: Orientation,
) -> Result<DecodedImage, ImageRefusal> {
    let value = orientation.value();
    if value == 1 {
        return Ok(DecodedImage {
            rgb: stored,
            width,
            height,
        });
    }
    let (w, h) = (width as usize, height as usize);
    let (out_w, out_h) = if orientation.transposes() {
        (h, w)
    } else {
        (w, h)
    };
    let mut out = allocate(stored.len())?;
    let short = ImageRefusal::Malformed("an orientation outside the image");
    for (index, pixel) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (x, y) = (index % out_w, index / out_w);
        // The stored pixel shown at (x, y).
        let (sx, sy) = match value {
            2 => (w - 1 - x, y),
            3 => (w - 1 - x, h - 1 - y),
            4 => (x, h - 1 - y),
            5 => (y, x),
            6 => (y, h - 1 - x),
            7 => (w - 1 - y, h - 1 - x),
            8 => (w - 1 - y, x),
            _ => (x, y),
        };
        let at = 3 * (sy * w + sx);
        pixel.copy_from_slice(stored.get(at..at + 3).ok_or(short)?);
    }
    drop(stored);
    Ok(DecodedImage {
        rgb: out,
        width: out_w as u32,
        height: out_h as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // The whole walk as it stood before the block skip: the differential oracle.
    include!("image_byte_walk_reference.rs");

    /// A deterministic generator (xorshift64).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            if n == 0 {
                0
            } else {
                (self.next() % n as u64) as usize
            }
        }
    }

    /// One to eight edits aimed at what the walk reads: `FF` and its followers, block edges,
    /// truncations, deletions and repeated runs (ported from the independent review's fuzz).
    fn mutate(rng: &mut Rng, source: &[u8], out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(source);
        for _ in 0..1 + rng.below(8) {
            let len = out.len();
            if len == 0 {
                out.push(0xFF);
                continue;
            }
            let at = rng.below(len);
            match rng.below(11) {
                0 => out[at] ^= 1 << rng.below(8),
                1 => out[at] = 0xFF,
                2 => out[at] = [0x00, 0xD0, 0xD3, 0xD7][rng.below(4)],
                3 => out[at] = rng.next() as u8,
                4 => {
                    for i in 0..1 + rng.below(40) {
                        let byte = if i % 2 == 0 {
                            0xFF
                        } else {
                            [0x00, 0xFF, 0xD3, 0xD9, 0xDA, 0xC4][rng.below(6)]
                        };
                        out.insert(at.min(out.len()), byte);
                    }
                }
                5 => out.truncate(at),
                6 => {
                    let n = rng.below(64).min(len - at);
                    out.drain(at..at + n);
                }
                7 => {
                    if at + 1 < len {
                        out[at] = 0xFF;
                        out[at + 1] = [0x00, 0xD0, 0xD7, 0xD8, 0xD9, 0xFF, 0x01, 0xC4, 0xDA, 0xE1]
                            [rng.below(10)];
                    }
                }
                8 => {
                    let edge = at - at % 32 + 31;
                    if edge < len {
                        out[edge] = 0xFF;
                        if edge + 1 < len && rng.below(2) == 0 {
                            out[edge + 1] = [0x00, 0xD5, 0xFF][rng.below(3)];
                        }
                    }
                }
                9 => {
                    for _ in 0..rng.below(70) {
                        out.insert(at.min(out.len()), 0xFF);
                    }
                }
                _ => {
                    let from = rng.below(len);
                    let n = rng.below(128).min(len - from);
                    let run = out[from..from + n].to_vec();
                    let to = at.min(out.len());
                    out.splice(to..to, run);
                }
            }
        }
    }

    /// The crate's JPEG fixtures, every truncation of each, `mutations` mutants of each and
    /// `synthetic` random scans: the walk answers exactly as the byte walk did.
    fn walk_differential(mutations: usize, synthetic: usize) -> u64 {
        let directory = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images");
        let files: Vec<Vec<u8>> = std::fs::read_dir(directory)
            .expect("the fixtures")
            .map(|entry| entry.expect("an entry").path())
            .filter(|path| path.extension().is_some_and(|e| e == "jpg"))
            .map(|path| std::fs::read(path).expect("a fixture"))
            .collect();
        assert!(files.len() >= 8);
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let mut cases = 0_u64;
        let mut check = |bytes: &[u8]| {
            assert_eq!(
                jpeg_header(bytes),
                jpeg_header_byte_walk(bytes),
                "{} bytes",
                bytes.len()
            );
            cases += 1;
        };
        let mut scratch = Vec::new();
        for file in &files {
            check(file);
            let step = (file.len() / 2000).max(1);
            for end in (0..file.len()).step_by(step) {
                check(&file[..end]);
            }
            for _ in 0..mutations {
                mutate(&mut rng, file, &mut scratch);
                check(&scratch);
            }
        }
        let scan_header = [
            0xFF, 0xD8, 0xFF, 0xC0, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0, 0xFF, 0xDA, 0, 8, 1, 1, 0,
            0, 63, 0,
        ];
        for _ in 0..synthetic {
            let mut bytes = scan_header.to_vec();
            for _ in 0..rng.below(200) {
                bytes.push(match rng.below(6) {
                    0 => 0xFF,
                    1 => 0x00,
                    2 => 0xD0 + rng.below(8) as u8,
                    3 => 0xD9,
                    _ => rng.next() as u8,
                });
            }
            check(&bytes);
        }
        cases
    }

    #[test]
    fn the_walk_answers_as_the_byte_walk_did() {
        assert!(walk_differential(300, 20_000) > 30_000);
    }

    /// The same at length (`--ignored --release`, about half a minute).
    #[test]
    #[ignore]
    fn the_walk_answers_as_the_byte_walk_did_long() {
        assert!(walk_differential(40_000, 2_000_000) > 2_000_000);
    }

    /// **A scan of dense stuffing is never slower than the byte walk** (independent review,
    /// MEDIUM), the whole header walk this time: 32 MiB of each pattern after a valid header.
    #[test]
    #[ignore]
    fn the_walk_is_not_slower_than_the_byte_walk() {
        let header: Vec<u8> = [0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0]
            .into_iter()
            .chain([1_u8; 64])
            .chain([
                0xFF, 0xC4, 0, 20, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ])
            .chain([0xFF, 0xC0, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0])
            .chain([0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 63, 0])
            .collect();
        let patterns: [(&str, &[u8]); 4] = [
            ("12 FF 00", &[0x12, 0xFF, 0x00]),
            ("FF 00", &[0xFF, 0x00]),
            ("FF D3", &[0xFF, 0xD3]),
            ("data", &[0x12, 0x34]),
        ];
        for (name, pattern) in patterns {
            let mut bytes = header.clone();
            while bytes.len() < 32 << 20 {
                bytes.extend_from_slice(pattern);
            }
            bytes.extend_from_slice(&[0xFF, 0xD9]);
            let best = |walk: fn(&[u8]) -> Result<ImageHeader, ImageRefusal>| {
                (0..5)
                    .map(|_| {
                        let started = std::time::Instant::now();
                        let read = std::hint::black_box(walk(std::hint::black_box(&bytes)));
                        assert!(read.is_ok(), "{name}: {read:?}");
                        started.elapsed()
                    })
                    .min()
                    .unwrap_or_default()
            };
            let (block, walk) = (best(jpeg_header), best(jpeg_header_byte_walk));
            eprintln!("{name}: walk {block:?} byte walk {walk:?}");
            assert!(block <= walk, "{name}: walk {block:?} byte walk {walk:?}");
        }
    }

    /// The walk's skip over entropy-coded data as it stood before the block scan, verbatim in
    /// effect: one turn per byte run, per stuffed zero and per restart.
    fn byte_walk_skip(bytes: &[u8]) -> Option<usize> {
        let mut at = 0_usize;
        loop {
            let byte = *bytes.get(at)?;
            if byte != 0xFF {
                let rest = bytes.get(at..).unwrap_or_default();
                at += rest.iter().position(|b| *b == 0xFF)?;
                continue;
            }
            match bytes.get(at + 1) {
                Some(0x00 | 0xD0..=0xD7) => at += 2,
                _ => return Some(at),
            }
        }
    }

    /// Bytes from the alphabet that matters to the skip, `0xFF` and its followers often.
    fn scan_bytes(state: &mut u64, length: usize) -> Vec<u8> {
        (0..length)
            .map(|_| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                match *state % 8 {
                    0 | 1 => 0xFF,
                    2 => 0x00,
                    3 => 0xD0 + (*state >> 8) as u8 % 8,
                    4 => [0xD8, 0xD9, 0xDA, 0xC4, 0x01][(*state >> 8) as usize % 5],
                    _ => (*state >> 16) as u8,
                }
            })
            .collect()
    }

    fn differential(cases: u64, longest: usize) {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        for case in 0..cases {
            let length = (state as usize ^ case as usize) % (longest + 1);
            let bytes = scan_bytes(&mut state, length);
            assert_eq!(
                next_scan_marker(&bytes),
                byte_walk_skip(&bytes),
                "{bytes:02X?}"
            );
        }
    }

    #[test]
    fn the_block_skip_stops_where_the_byte_walk_stopped() {
        differential(200_000, 160);
    }

    /// The same differential at length (`--ignored`, release: about a minute).
    #[test]
    #[ignore]
    fn the_block_skip_stops_where_the_byte_walk_stopped_long() {
        differential(50_000_000, 400);
    }

    #[test]
    fn the_scan_skip_passes_stuffed_zeros_and_restarts_only() {
        // Data bytes, `FF 00`, `FF D0`..`FF D7` are skipped; any other byte after `FF`, and an
        // `FF` that ends the bytes, stop the skip there.
        let data = [0x12_u8; 40];
        for stop in [0x01_u8, 0xC4, 0xCF, 0xD8, 0xD9, 0xDA, 0xFF] {
            let mut bytes = data.to_vec();
            bytes.extend_from_slice(&[0xFF, 0x00, 0x34, 0xFF, 0xD0, 0xFF, 0xD7, 0x56]);
            let marker = bytes.len();
            bytes.extend_from_slice(&[0xFF, stop, 0xFF, 0x00]);
            assert_eq!(next_scan_marker(&bytes), Some(marker), "{stop:#x}");
        }
        let mut bytes = data.to_vec();
        bytes.extend_from_slice(&[0xFF, 0x00, 0xFF]);
        assert_eq!(next_scan_marker(&bytes), Some(bytes.len() - 1));
        bytes.pop();
        assert_eq!(next_scan_marker(&bytes), None);
        assert_eq!(next_scan_marker(&[0xFF, 0xD7]), None);
        assert_eq!(next_scan_marker(&[]), None);
    }

    #[test]
    fn the_scan_skip_stops_at_a_marker_wherever_it_stands() {
        for length in [2_usize, 31, 32, 33, 64, 95, 100] {
            assert_eq!(next_scan_marker(&vec![0xFE; length]), None);
            for at in 0..length - 1 {
                let mut bytes = vec![0x00; length];
                bytes[at] = 0xFF;
                bytes[at + 1] = 0xD9;
                assert_eq!(next_scan_marker(&bytes), Some(at), "{length} {at}");
                // A stuffed zero before it, split across a block edge or not, is passed.
                if at >= 2 {
                    bytes[at - 2] = 0xFF;
                    assert_eq!(next_scan_marker(&bytes), Some(at), "{length} {at}");
                }
            }
        }
    }

    /// **The skip is never slower than the byte walk** (independent review, MEDIUM): 32 MiB of
    /// each pattern, release build only (`--ignored --release`); the hostile one is `12 FF 00`.
    #[test]
    #[ignore]
    fn the_block_skip_is_not_slower_than_the_byte_walk() {
        let patterns: [(&str, &[u8]); 5] = [
            ("12 FF 00", &[0x12, 0xFF, 0x00]),
            ("FF 00", &[0xFF, 0x00]),
            ("FF D3", &[0xFF, 0xD3]),
            ("data", &[0x12, 0x34]),
            ("FF 00 every 61 bytes", &[0x55; 59]),
        ];
        for (name, pattern) in patterns {
            let mut bytes = Vec::with_capacity((32 << 20) + 64);
            while bytes.len() < 32 << 20 {
                bytes.extend_from_slice(pattern);
                if name.starts_with("FF 00 every") {
                    bytes.extend_from_slice(&[0xFF, 0x00]);
                }
            }
            bytes.extend_from_slice(&[0xFF, 0xD9]);
            let best = |skip: fn(&[u8]) -> Option<usize>| {
                (0..5)
                    .map(|_| {
                        let started = std::time::Instant::now();
                        let found = std::hint::black_box(skip(std::hint::black_box(&bytes)));
                        assert_eq!(found, Some(bytes.len() - 2));
                        started.elapsed()
                    })
                    .min()
                    .unwrap_or_default()
            };
            let (block, walk) = (best(next_scan_marker), best(byte_walk_skip));
            eprintln!("{name}: block {block:?} byte walk {walk:?}");
            assert!(block <= walk, "{name}: block {block:?} byte walk {walk:?}");
        }
    }

    #[test]
    fn the_exif_orientation_is_read_in_both_byte_orders() {
        let tiff = |little: bool, value: u16| {
            let mut t = Vec::new();
            if little {
                t.extend_from_slice(b"II*\0");
                t.extend_from_slice(&8_u32.to_le_bytes());
                t.extend_from_slice(&1_u16.to_le_bytes());
                t.extend_from_slice(&274_u16.to_le_bytes());
                t.extend_from_slice(&3_u16.to_le_bytes());
                t.extend_from_slice(&1_u32.to_le_bytes());
                t.extend_from_slice(&value.to_le_bytes());
                t.extend_from_slice(&[0, 0]);
            } else {
                t.extend_from_slice(b"MM\0*");
                t.extend_from_slice(&8_u32.to_be_bytes());
                t.extend_from_slice(&1_u16.to_be_bytes());
                t.extend_from_slice(&274_u16.to_be_bytes());
                t.extend_from_slice(&3_u16.to_be_bytes());
                t.extend_from_slice(&1_u32.to_be_bytes());
                t.extend_from_slice(&value.to_be_bytes());
                t.extend_from_slice(&[0, 0]);
            }
            t
        };
        assert_eq!(tiff_orientation(&tiff(true, 6)).value(), 6);
        assert_eq!(tiff_orientation(&tiff(false, 8)).value(), 8);
        assert_eq!(tiff_orientation(&tiff(true, 9)).value(), 1, "out of range");
        assert_eq!(tiff_orientation(&tiff(true, 6)[..15]).value(), 1, "cut");
        let mut prefixed = b"Exif\0\0".to_vec();
        prefixed.extend(tiff(false, 3));
        assert_eq!(tiff_orientation(&prefixed).value(), 3);
    }

    #[test]
    fn the_worst_decode_demand_bounds_the_extreme_headers() {
        let worst = IMAGE_LIMITS.worst_decode_demand();
        let limits = IMAGE_LIMITS;
        let max = limits.max_encoded_bytes;
        for (width, height) in [
            (16_384, 1024),
            (1024, 16_384),
            (4096, 4096),
            (16_384, 1),
            (1, 1),
        ] {
            for orientation in [Orientation(1), Orientation(6)] {
                for shape in [
                    Shape::Jpeg {
                        components: 3,
                        h_max: 4,
                        v_max: 4,
                        whole_plane: true,
                        metadata: max,
                        app_segments: MAX_JPEG_METADATA_SEGMENTS,
                        work: MAX_JPEG_SCAN_WORK,
                    },
                    Shape::Png {
                        output_channels: 4,
                        stored_bits: 64,
                    },
                ] {
                    let header = ImageHeader {
                        format: ImageFormat::Png,
                        width,
                        height,
                        orientation,
                        encoded: max,
                        shape,
                    };
                    assert!(
                        header.decode_demand() <= worst,
                        "{width} x {height} {shape:?}: {} > {worst}",
                        header.decode_demand()
                    );
                }
            }
        }
    }

    #[test]
    fn every_orientation_maps_a_corner_where_tiff_says() {
        // A 3 × 2 image whose pixel (x, y) is the byte 10·y + x in every channel.
        let stored: Vec<u8> = (0..2_u8)
            .flat_map(|y| (0..3_u8).flat_map(move |x| [10 * y + x; 3]))
            .collect();
        let at = |image: &DecodedImage, x: usize, y: usize| {
            image.rgb[3 * (y * image.width as usize + x)]
        };
        // The displayed top-left pixel is the stored corner the orientation names.
        for (value, top_left, size) in [
            (1, 0, (3, 2)),
            (2, 2, (3, 2)),
            (3, 12, (3, 2)),
            (4, 10, (3, 2)),
            (5, 0, (2, 3)),
            (6, 10, (2, 3)),
            (7, 12, (2, 3)),
            (8, 2, (2, 3)),
        ] {
            let image = orient(stored.clone(), 3, 2, Orientation(value)).unwrap();
            assert_eq!((image.width, image.height), size, "{value}");
            assert_eq!(at(&image, 0, 0), top_left, "{value}");
        }
    }
}
