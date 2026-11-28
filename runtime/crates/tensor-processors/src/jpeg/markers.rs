// =============================================================================
// File: jpeg/markers.rs
// Description: The decoder's marker segments (annex §B and §H): frame, scan, Huffman, quantisation and restart-interval segments, the Adobe and AVI1 application segments, and the colour model, validated as `image-decode` v1 validates them.
// Example: let header = Header::read(file)?; let scan = header.first_scan;
// =============================================================================

use super::bits::marker_code;
use super::error::JpegError;
use super::geometry::FrameComponent;
use super::huffman::{HuffmanTable, TableClass};
use super::output::ColourModel;

/// The natural-order index of each zig-zag position (T.81 Figure A.6).
pub(crate) const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// One marker segment: its code, its body and the offset after it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Segment<'a> {
    pub(crate) code: u8,
    pub(crate) body: &'a [u8],
    /// Where the body starts in the file.
    pub(crate) body_at: usize,
    pub(crate) next: usize,
}

/// The segment whose marker's 0xFF is at `at` (fill bytes before the code are skipped).
///
/// # Errors
/// `Malformed` for a length below 2 or a body past the end of the file.
pub(crate) fn segment_at(data: &[u8], at: usize) -> Result<Segment<'_>, JpegError> {
    let short = JpegError::Malformed("the JPEG ends inside a marker segment");
    let (code, after) = marker_code(data, at);
    if matches!(code, 0x01 | 0xD0..=0xD9) {
        return Ok(Segment {
            code,
            body: &[],
            body_at: after,
            next: after,
        });
    }
    let length = data
        .get(after..after + 2)
        .map(|b| {
            usize::from(u16::from_be_bytes([
                b.first().copied().unwrap_or(0),
                b.get(1).copied().unwrap_or(0),
            ]))
        })
        .ok_or(short)?;
    if length < 2 {
        return Err(JpegError::Malformed(
            "a JPEG segment shorter than its length",
        ));
    }
    let body = data.get(after + 2..after + length).ok_or(short)?;
    Ok(Segment {
        code,
        body,
        body_at: after + 2,
        next: after + length,
    })
}

/// Whether `image-decode` v1 knows a marker where entropy-coded data ends (annex §H.4): the frame,
/// table, scan, restart and image markers, COM, and APP0, APP1, APP2, APP13 and APP14.
pub(crate) const fn known_after_data(code: u8) -> bool {
    matches!(
        code,
        0xC0 | 0xC1 | 0xC2 | 0xC4 | 0xCC | 0xD0..=0xDD | 0xE0 | 0xE1 | 0xE2 | 0xED | 0xEE | 0xFE
    )
}

/// The colour transform an Adobe APP14 segment or the frame names, before the decode-time rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Transform {
    YCbCr,
    Luma,
    Cmyk,
    Ycck,
    Rgb,
}

impl Transform {
    const fn components(self) -> usize {
        match self {
            Self::Luma => 1,
            Self::YCbCr | Self::Rgb => 3,
            Self::Cmyk | Self::Ycck => 4,
        }
    }
}

/// The Huffman and quantisation tables and the restart interval in force.
pub(crate) struct Tables {
    pub(crate) dc: [Option<HuffmanTable>; 4],
    pub(crate) ac: [Option<HuffmanTable>; 4],
    /// Natural order.
    pub(crate) quant: [Option<[i32; 64]>; 4],
    pub(crate) restart: usize,
    /// How many restart-interval segments were read (the sequential scans' restart counter is set
    /// at each one).
    pub(crate) restart_segments: usize,
    pub(crate) mjpeg: bool,
}

impl Tables {
    const fn new() -> Self {
        Self {
            dc: [None, None, None, None],
            ac: [None, None, None, None],
            quant: [None; 4],
            restart: 0,
            restart_segments: 0,
            mjpeg: false,
        }
    }

    /// A DHT body (annex §B.2): while more than 16 bytes remain, a class and slot byte, sixteen
    /// counts and their symbols; nothing may remain.
    pub(crate) fn huffman(&mut self, body: &[u8]) -> Result<(), JpegError> {
        let mut rest = body;
        while rest.len() > 16 {
            let info = rest.first().copied().unwrap_or(0);
            let (class, slot) = (info >> 4, usize::from(info & 15));
            if slot >= 4 || class > 1 {
                return Err(JpegError::Malformed("a JPEG Huffman table's class or slot"));
            }
            let mut counts = [0_u8; 16];
            for (c, b) in counts.iter_mut().zip(rest.iter().skip(1)) {
                *c = *b;
            }
            rest = rest.get(17..).unwrap_or_default();
            let total: usize = counts.iter().map(|c| usize::from(*c)).sum();
            if total > 256 || total > rest.len() {
                return Err(JpegError::Malformed(
                    "a JPEG Huffman table longer than its segment",
                ));
            }
            let symbols = rest.get(..total).unwrap_or_default();
            let class = if class == 0 {
                TableClass::Dc
            } else {
                TableClass::Ac
            };
            let table = HuffmanTable::build(&counts, symbols, class)?;
            let tables = if class == TableClass::Dc {
                &mut self.dc
            } else {
                &mut self.ac
            };
            if let Some(entry) = tables.get_mut(slot) {
                *entry = Some(table);
            }
            rest = rest.get(total..).unwrap_or_default();
        }
        if !rest.is_empty() {
            return Err(JpegError::Malformed("a JPEG Huffman segment's length"));
        }
        Ok(())
    }

    /// A DQT body (annex §B.3): the tables replace those of their slots.
    pub(crate) fn quantisation(&mut self, body: &[u8]) -> Result<(), JpegError> {
        read_quantisation(body, &mut self.quant)
    }

    /// A DRI body: exactly the two-byte interval.
    pub(crate) fn restart_interval(&mut self, body: &[u8]) -> Result<(), JpegError> {
        let [hi, lo] = *body else {
            return Err(JpegError::Malformed(
                "a JPEG restart-interval segment's length",
            ));
        };
        self.restart = usize::from(u16::from_be_bytes([hi, lo]));
        self.restart_segments += 1;
        Ok(())
    }

    /// The default tables of a motion-JPEG frame (T.81 K.3, the OpenDML AVI1 convention), in the
    /// slots no DHT filled.
    pub(crate) fn fill_mjpeg_defaults(&mut self) -> Result<(), JpegError> {
        const DC_LUMA: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
        const DC_CHROMA: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
        const DC_SYMBOLS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        const AC_LUMA: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
        const AC_CHROMA: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
        if self.dc.first().is_some_and(Option::is_none)
            && let Some(slot) = self.dc.get_mut(0)
        {
            *slot = Some(HuffmanTable::build(&DC_LUMA, &DC_SYMBOLS, TableClass::Dc)?);
        }
        if self.dc.get(1).is_some_and(Option::is_none)
            && let Some(slot) = self.dc.get_mut(1)
        {
            *slot = Some(HuffmanTable::build(
                &DC_CHROMA,
                &DC_SYMBOLS,
                TableClass::Dc,
            )?);
        }
        if self.ac.first().is_some_and(Option::is_none)
            && let Some(slot) = self.ac.get_mut(0)
        {
            *slot = Some(HuffmanTable::build(
                &AC_LUMA,
                &AC_LUMA_SYMBOLS,
                TableClass::Ac,
            )?);
        }
        if self.ac.get(1).is_some_and(Option::is_none)
            && let Some(slot) = self.ac.get_mut(1)
        {
            *slot = Some(HuffmanTable::build(
                &AC_CHROMA,
                &AC_CHROMA_SYMBOLS,
                TableClass::Ac,
            )?);
        }
        Ok(())
    }
}

/// A DQT body (annex §B.3): precision 0 (bytes) or 1 (big-endian 16-bit), slots 0–3, each table
/// stored in natural order into `slots`.
pub(crate) fn read_quantisation(
    body: &[u8],
    slots: &mut [Option<[i32; 64]>; 4],
) -> Result<(), JpegError> {
    let mut rest = body;
    while let Some(&info) = rest.first() {
        let precision = usize::from(info >> 4);
        let slot = usize::from(info & 15);
        let bytes = 64 * (precision + 1);
        if bytes + 1 > rest.len() {
            return Err(JpegError::Malformed(
                "a JPEG quantisation table longer than its segment",
            ));
        }
        let values = rest.get(1..1 + bytes).unwrap_or_default();
        let mut table = [0_i32; 64];
        match precision {
            0 => {
                for (n, v) in ZIGZAG.iter().zip(values) {
                    if let Some(slot) = table.get_mut(usize::from(*n)) {
                        *slot = i32::from(*v);
                    }
                }
            }
            1 => {
                for (n, pair) in ZIGZAG.iter().zip(values.as_chunks::<2>().0.iter()) {
                    if let (Some(slot), [hi, lo]) = (table.get_mut(usize::from(*n)), pair) {
                        *slot = i32::from(u16::from_be_bytes([*hi, *lo]));
                    }
                }
            }
            _ => {
                return Err(JpegError::Malformed(
                    "a JPEG quantisation table's precision",
                ));
            }
        }
        if slot >= 4 {
            return Err(JpegError::Malformed("a JPEG quantisation table's slot"));
        }
        if let Some(entry) = slots.get_mut(slot) {
            *entry = Some(table);
        }
        rest = rest.get(1 + bytes..).unwrap_or_default();
    }
    Ok(())
}

/// T.81 Table K.5's symbols.
const AC_LUMA_SYMBOLS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];

/// T.81 Table K.6's symbols.
const AC_CHROMA_SYMBOLS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];

/// A scan header (annex §B.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScanHeader {
    /// Per scan component: its frame index, DC table slot and AC table slot.
    pub(crate) components: [(usize, usize, usize); 4],
    pub(crate) count: usize,
    pub(crate) ss: u8,
    pub(crate) se: u8,
    pub(crate) ah: u8,
    pub(crate) al: u8,
}

impl ScanHeader {
    /// The scan's components.
    pub(crate) fn components(&self) -> &[(usize, usize, usize)] {
        self.components.get(..self.count).unwrap_or_default()
    }

    /// An SOS body against the frame's component identifiers.
    pub(crate) fn read(body: &[u8], frame_ids: &[u8]) -> Result<Self, JpegError> {
        let bad = JpegError::Malformed("a JPEG scan header");
        let count = usize::from(body.first().copied().ok_or(bad)?);
        if body.len() != 4 + 2 * count || !(1..=4).contains(&count) {
            return Err(bad);
        }
        let mut components = [(0, 0, 0); 4];
        let mut seen = [None; 4];
        for (i, selector) in body
            .get(1..1 + 2 * count)
            .unwrap_or_default()
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
        {
            let [id, tables] = *selector;
            if seen.contains(&Some(id)) {
                return Err(JpegError::Malformed("a JPEG scan names a component twice"));
            }
            if let Some(slot) = seen.get_mut(i) {
                *slot = Some(id);
            }
            let index = frame_ids.iter().position(|c| *c == id).ok_or(bad)?;
            let (td, ta) = (usize::from(tables >> 4), usize::from(tables & 15));
            if td >= 4 || ta >= 4 {
                return Err(JpegError::Malformed("a JPEG scan's table selector"));
            }
            if let Some(slot) = components.get_mut(i) {
                *slot = (index, td, ta);
            }
        }
        let tail = body.get(1 + 2 * count..).unwrap_or_default();
        let [ss, se, approximation] = *tail else {
            return Err(bad);
        };
        let (ah, al) = (approximation >> 4, approximation & 15);
        if ss > se || ss > 63 || se > 63 || ah > 13 || al > 13 {
            return Err(JpegError::Malformed(
                "a JPEG scan's spectral or approximation range",
            ));
        }
        Ok(Self {
            components,
            count,
            ss,
            se,
            ah,
            al,
        })
    }
}

/// What the segments before the first scan say.
pub(crate) struct Header {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) progressive: bool,
    /// Per frame component: identifier, `H`, `V`, `Tq`.
    pub(crate) frame: [FrameComponent; 3],
    pub(crate) components: usize,
    pub(crate) transform: Transform,
    pub(crate) tables: Tables,
    pub(crate) first_scan: ScanHeader,
    /// Where the first scan's entropy-coded data starts.
    pub(crate) data_at: usize,
}

/// An Adobe APP14 segment at `segment` (annex §F.2): `Some(transform)`, or `None` when the
/// segment is not Adobe's.
pub(crate) fn adobe(
    data: &[u8],
    segment: &Segment<'_>,
    length: usize,
) -> Result<Option<Transform>, JpegError> {
    let Some(name) = data.get(segment.body_at..segment.body_at + 5) else {
        return Err(JpegError::Malformed(
            "an APP14 segment at the end of the JPEG",
        ));
    };
    if name != b"Adobe" {
        return Ok(None);
    }
    if length < 14 {
        return Err(JpegError::Malformed("a short Adobe APP14 segment"));
    }
    match segment.body.get(11) {
        Some(0) => Ok(Some(Transform::Cmyk)),
        Some(1) => Ok(Some(Transform::YCbCr)),
        Some(2) => Ok(Some(Transform::Ycck)),
        _ => Err(JpegError::Malformed("an Adobe APP14 colour transform")),
    }
}

impl Header {
    /// Reads every segment from the start of image to the first scan header.
    ///
    /// # Errors
    /// `Malformed` or `Unsupported` for a segment `image-decode` v1 refuses.
    pub(crate) fn read(data: &[u8]) -> Result<Self, JpegError> {
        let mut at = 2_usize;
        let mut tables = Tables::new();
        let mut transform = Transform::YCbCr;
        let mut frame: Option<(usize, usize, bool, [FrameComponent; 3], usize)> = None;
        loop {
            if data.get(at) != Some(&0xFF) {
                return Err(JpegError::Malformed(
                    "a JPEG segment is not followed by a marker",
                ));
            }
            let segment = segment_at(data, at)?;
            let length = segment.body.len() + 2;
            match segment.code {
                0xC0..=0xC2 => {
                    if frame.is_some() {
                        return Err(JpegError::Malformed("a second JPEG frame header"));
                    }
                    let (width, height, components, count) = read_frame(segment.body)?;
                    if count == 1 {
                        transform = Transform::Luma;
                    }
                    frame = Some((width, height, segment.code == 0xC2, components, count));
                }
                0xC4 => tables.huffman(segment.body)?,
                0xDB => tables.quantisation(segment.body)?,
                0xDD => tables.restart_interval(segment.body)?,
                0xE0 => {
                    if segment.body.starts_with(b"AVI1\0") {
                        tables.mjpeg = true;
                    }
                }
                0xEE => {
                    if let Some(t) = adobe(data, &segment, length)? {
                        transform = t;
                    }
                }
                0xCC | 0xDC => {
                    return Err(JpegError::Unsupported(
                        "a JPEG arithmetic-conditioning or number-of-lines segment",
                    ));
                }
                0xD9 => return Err(JpegError::Malformed("a JPEG ends before its first scan")),
                0xC3 | 0xC5..=0xCB | 0xCD..=0xCF => {
                    return Err(JpegError::Unsupported(
                        "a JPEG coding process other than Huffman DCT",
                    ));
                }
                0xDA => {
                    let Some((width, height, progressive, components, count)) = frame else {
                        return Err(JpegError::Malformed("a JPEG scan before its frame header"));
                    };
                    let ids: [u8; 3] = [components[0].0, components[1].0, components[2].0];
                    let first_scan =
                        ScanHeader::read(segment.body, ids.get(..count).unwrap_or_default())?;
                    if count == 3 && ids == *b"RGB" {
                        transform = Transform::Rgb;
                    }
                    return Ok(Self {
                        width,
                        height,
                        progressive,
                        frame: components,
                        components: count,
                        transform,
                        tables,
                        first_scan,
                        data_at: segment.next,
                    });
                }
                _ => {}
            }
            at = segment.next;
        }
    }

    /// The colour model the components are converted with (annex §F.2), after the decode-time
    /// rules: three components named CMYK are RGB; a model of more components than the frame's is
    /// refused, but YCCK, which becomes YCbCr.
    pub(crate) fn colour_model(&self) -> Result<ColourModel, JpegError> {
        let n = self.components;
        let mut t = self.transform;
        if n == 3 && t == Transform::Cmyk {
            t = Transform::Rgb;
        }
        if t.components() > n {
            if t == Transform::Ycck {
                t = Transform::YCbCr;
            } else {
                return Err(JpegError::Malformed(
                    "a JPEG whose colour transform needs more components than it has",
                ));
            }
        }
        match (t, n) {
            (Transform::YCbCr, 3) => Ok(ColourModel::YCbCr),
            (Transform::Rgb, 3) => Ok(ColourModel::Rgb),
            (Transform::Luma, 1) => Ok(ColourModel::Grey),
            _ => Err(JpegError::Unsupported("a JPEG colour model")),
        }
    }
}

/// A SOF0–SOF2 body: width, height, components (precision and count as the header walk checked).
fn read_frame(body: &[u8]) -> Result<(usize, usize, [FrameComponent; 3], usize), JpegError> {
    let bad = JpegError::Malformed("a JPEG frame header");
    let [precision, h0, h1, w0, w1, count, rest @ ..] = body else {
        return Err(bad);
    };
    if *precision != 8 {
        return Err(JpegError::Unsupported(
            "a JPEG sample precision other than 8 bits",
        ));
    }
    let count = usize::from(*count);
    if !matches!(count, 1 | 3) || rest.len() != 3 * count {
        return Err(JpegError::Unsupported(
            "a JPEG of other than one or three components",
        ));
    }
    let height = usize::from(u16::from_be_bytes([*h0, *h1]));
    let width = usize::from(u16::from_be_bytes([*w0, *w1]));
    let mut components = [(0_u8, 1_u8, 1_u8, 0_u8); 3];
    for (slot, c) in components.iter_mut().zip(rest.as_chunks::<3>().0.iter()) {
        let [id, factors, tq] = *c;
        let (h, v) = (factors >> 4, factors & 15);
        if !(1..=4).contains(&h) || !(1..=4).contains(&v) {
            return Err(JpegError::Malformed("a JPEG sampling factor"));
        }
        if h == 3 {
            return Err(JpegError::Unsupported(
                "a JPEG horizontal sampling factor of 3",
            ));
        }
        if tq >= 4 {
            return Err(JpegError::Malformed("a JPEG quantisation table selector"));
        }
        *slot = (id, h, v, tq);
    }
    let ids = components.get(..count).unwrap_or_default();
    if ids
        .iter()
        .enumerate()
        .any(|(i, c)| ids.iter().skip(i + 1).any(|d| d.0 == c.0))
    {
        return Err(JpegError::Malformed("a JPEG frame names a component twice"));
    }
    Ok((width, height, components, count))
}
