// =============================================================================
// File: image_byte_walk_reference.rs
// Description: Test oracle only: the JPEG header walk exactly as it stood on main `c2cc64b1`, before the block skip over entropy-coded data, renamed `jpeg_header_byte_walk`. Included by `image.rs`'s tests, never compiled into the library.
// Example: assert_eq!(jpeg_header(&bytes), jpeg_header_byte_walk(&bytes));
// =============================================================================

fn jpeg_header_byte_walk(bytes: &[u8]) -> Result<ImageHeader, ImageRefusal> {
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
        let byte = *bytes.get(at).ok_or(truncated)?;
        if byte != 0xFF {
            if in_scan {
                // Entropy-coded data, up to the next 0xFF.
                let rest = bytes.get(at..).unwrap_or_default();
                at += rest.iter().position(|b| *b == 0xFF).ok_or(truncated)?;
                continue;
            }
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
