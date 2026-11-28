// =============================================================================
// File: image_export.rs
// Description: The host's side of a transfer image's export (ABI 28 group 30 and ABI 49 group 43): the one loop that
//              reads an image window by window, into the sink's own span where the sink keeps the image whole, and the
//              whole image a tier takes.
// Example: export_windows(sink, total, length, |offset, into| device.export(offset, into))?;
// =============================================================================

//! **A window is copied once, by the device, into the image itself.** The exporter used to read every window into one
//! reused 32 MiB buffer and hand it to the sink, which copied it again into the image it kept
//! ([`crate::execute::PrefixImageSink::window`]). A device that stages a part through its transfer banks then paid
//! card to bank, bank to window and window to image (the 3090's split of 2026-11-25: its group 43 export fell from
//! 12.9 to 10.0 GB/s on the banks, the memcpy out of a bank at 15.6 GB/s the larger part). The sink now lends the
//! image's own next span ([`crate::execute::PrefixImageSink::lend`]), so the device's last copy lands in the image; a
//! sink that keeps no whole image in memory (a stream to a tier) lends nothing and is handed the window as before.

use crate::error::ServingResult;
use crate::execute::PrefixImageSink;
use crate::prefix_cache::TierBytes;
use tenta_device::plugin::ffi::RegionWriter;

/// **One export's windows, each read by `read` into the sink's own span where it lends one and into one reused
/// window otherwise** (the two exports' one loop: a prefix image's, group 30, and a seat image's, group 43). `read`
/// writes the image's bytes from `offset` into the slice it is given and answers the image's length as the device
/// states it now; an answer that is not `total` is no image (the staging or the seat moved since the query), not a
/// short one. `false` where the sink gave the image up or the window could not be allocated.
pub(crate) fn export_windows(
    sink: &mut dyn PrefixImageSink,
    total: u64,
    length: usize,
    mut read: impl FnMut(u64, &mut [u8]) -> ServingResult<u64>,
) -> ServingResult<bool> {
    use tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES;
    // One window, read and handed over and read over, made only for a sink that lends nothing: zeroed once by the
    // allocator (pages the OS hands out zeroed, never a fill pass), then overwritten window by window, so no window is
    // zero-filled before the plugin writes it.
    let mut window: Option<Vec<u8>> = None;
    let mut offset = 0;
    while offset < length {
        let end = offset
            .saturating_add(PREFIX_TRANSFER_WINDOW_BYTES)
            .min(length);
        let bytes = end - offset;
        if let Some(span) = sink.lend(bytes) {
            if span.len() != bytes || read(offset as u64, span)? != total || !sink.lent(bytes) {
                return Ok(false);
            }
        } else {
            if window.is_none() {
                window = zeroed_window(PREFIX_TRANSFER_WINDOW_BYTES.min(length));
            }
            let Some(piece) = window.as_mut().and_then(|window| window.get_mut(..bytes)) else {
                return Ok(false);
            };
            if read(offset as u64, piece)? != total || !sink.window(piece) {
                return Ok(false);
            }
        }
        offset = end;
    }
    Ok(true)
}

/// **An image a tier takes whole, written in order**, filled either in place, a lent span at a time, or from a window.
///
/// **Its bytes are the move pool's chunks where the pool lends them** ([`Self::in_chunks`]; the 3090's split of
/// 2026-11-24: of a 8K seat's 430 ms swap-out, 339-362 ms were the first touch of the image's fresh pages, on both of
/// its export roads): memory reserved, touched and registered at start (the owner's rule of 2026-11-18), which the
/// tier then keeps as the image itself, with no copy. Elsewhere they are allocated once at the image's length (zeroed
/// pages from the allocator, never a fill pass).
#[derive(Debug)]
pub(crate) struct WholeImage {
    parts: Parts,
    length: usize,
    filled: usize,
}

#[derive(Debug)]
enum Parts {
    Heap(Vec<u8>),
    /// Chunks in order, every one whole but the last.
    Chunks(Vec<RegionWriter>),
}

impl WholeImage {
    /// An image of `length` bytes, nothing written; `None` where the allocator cannot give it.
    pub(crate) fn of(length: usize) -> Option<Self> {
        Some(Self {
            parts: Parts::Heap(zeroed_window(length)?),
            length,
            filled: 0,
        })
    }

    /// **An image of `length` bytes in `chunks`, in order**, nothing written; `None` (the chunks given back) where
    /// they cannot hold it or one of them would hold none of it.
    pub(crate) fn in_chunks(chunks: Vec<RegionWriter>, length: usize) -> Option<Self> {
        let mut left = length;
        for chunk in &chunks {
            let size = usize::try_from(chunk.len()).ok()?;
            if left == 0 || size == 0 {
                return None;
            }
            left = left.saturating_sub(size);
        }
        (length > 0 && left == 0).then_some(Self {
            parts: Parts::Chunks(chunks),
            length,
            filled: 0,
        })
    }

    /// Whether the image's bytes are the move pool's chunks.
    #[cfg(test)]
    pub(crate) const fn in_chunks_held(&self) -> bool {
        matches!(self.parts, Parts::Chunks(_))
    }

    /// The image's bytes from its next one to the end of the piece that byte lies in (the whole rest of a heap image,
    /// the rest of a chunk), empty at the image's end.
    fn rest_of_piece(&mut self) -> &mut [u8] {
        let (filled, length) = (self.filled, self.length);
        match &mut self.parts {
            Parts::Heap(bytes) => bytes.get_mut(filled..).unwrap_or(&mut []),
            Parts::Chunks(chunks) => {
                let mut start = 0_usize;
                for chunk in chunks {
                    let bytes = chunk.bytes_mut();
                    let end = start.saturating_add(bytes.len()).min(length);
                    if filled < end {
                        return bytes
                            .get_mut(filled - start..end - start)
                            .unwrap_or(&mut []);
                    }
                    start = end;
                }
                &mut []
            }
        }
    }

    /// The next `bytes` bytes of the image, `None` past its end or where they would cross two chunks (the exporter then
    /// hands the window over, [`Self::window`], which crosses).
    pub(crate) fn lend(&mut self, bytes: usize) -> Option<&mut [u8]> {
        self.rest_of_piece().get_mut(..bytes)
    }

    /// The span lent last was written; `false` past the image's end.
    pub(crate) fn lent(&mut self, bytes: usize) -> bool {
        match self.filled.checked_add(bytes) {
            Some(end) if end <= self.length => {
                self.filled = end;
                true
            }
            _ => false,
        }
    }

    /// The next bytes of the image, copied in; `false` past its end.
    pub(crate) fn window(&mut self, bytes: &[u8]) -> bool {
        if self
            .filled
            .checked_add(bytes.len())
            .is_none_or(|end| end > self.length)
        {
            return false;
        }
        let mut left = bytes;
        while !left.is_empty() {
            let rest = self.rest_of_piece();
            let take = rest.len().min(left.len());
            let (now, later) = left.split_at(take);
            let Some(span) = rest.get_mut(..take).filter(|span| !span.is_empty()) else {
                return false;
            };
            span.copy_from_slice(now);
            self.filled += take;
            left = later;
        }
        true
    }

    /// The image, `None` unless every byte of it was written: the heap buffer, or the chunks as the regions the tier
    /// keeps (their leases ended, the bytes written theirs).
    pub(crate) fn whole(self) -> Option<TierBytes> {
        if self.filled != self.length {
            return None;
        }
        match self.parts {
            Parts::Heap(bytes) => Some(TierBytes::heap(bytes)),
            Parts::Chunks(chunks) => TierBytes::in_regions(
                chunks.into_iter().map(RegionWriter::into_shared).collect(),
                self.length,
            ),
        }
    }
}

/// **A zeroed window of `bytes` for an export's reads**, or `None` when the allocator cannot give it: one allocation the
/// allocator zeroes (`vec!` of zeros asks for zeroed pages), never a fill pass, and the caller overwrites it window by
/// window (AMD's note of 2026-11-17: a `resize` to zero every 32 MiB window cost an export more than the card's copy).
fn zeroed_window(bytes: usize) -> Option<Vec<u8>> {
    let mut window: Vec<u8> = Vec::new();
    window.try_reserve_exact(bytes).ok()?;
    drop(window);
    Some(vec![0_u8; bytes])
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]

    use super::*;
    use tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES;

    /// A sink over a [`WholeImage`] that lends its spans from window `lends_from` on and counts what it was asked.
    struct Sink {
        image: WholeImage,
        lends_from: usize,
        asked: usize,
        lent: usize,
        windows: usize,
        refuses_at: Option<usize>,
    }

    impl Sink {
        fn of(length: usize, lends_from: usize) -> Self {
            Self {
                image: WholeImage::of(length).unwrap(),
                lends_from,
                asked: 0,
                lent: 0,
                windows: 0,
                refuses_at: None,
            }
        }
    }

    impl PrefixImageSink for Sink {
        fn begin(&mut self, _image_bytes: u64) -> bool {
            true
        }

        fn window(&mut self, bytes: &[u8]) -> bool {
            self.windows += 1;
            self.image.window(bytes)
        }

        fn lend(&mut self, bytes: usize) -> Option<&mut [u8]> {
            self.asked += 1;
            if self.asked <= self.lends_from {
                return None;
            }
            self.image.lend(bytes)
        }

        fn lent(&mut self, bytes: usize) -> bool {
            self.lent += 1;
            self.refuses_at != Some(self.lent) && self.image.lent(bytes)
        }
    }

    /// The image's byte at `at`: a pattern no window boundary repeats.
    fn byte(at: usize) -> u8 {
        (at % 251) as u8 ^ (at / PREFIX_TRANSFER_WINDOW_BYTES) as u8
    }

    /// A device that writes the image's bytes from `offset` and answers `total`.
    fn device(total: u64) -> impl FnMut(u64, &mut [u8]) -> ServingResult<u64> {
        move |offset, into| {
            for (index, slot) in into.iter_mut().enumerate() {
                *slot = byte(offset as usize + index);
            }
            Ok(total)
        }
    }

    /// **An image is written whole and in order whether the sink lends every span, none, or only from a later
    /// window on**: two windows and a tail of 5 bytes; lent whole it takes no window and no copy of the exporter's;
    /// handed over it takes three windows; and a sink that starts to lend at its second window gets the first
    /// handed over and the rest in place, every byte where the device put it.
    ///
    /// **Mutation caught:** a lent span that is not counted written (the image ends short and is no image); a loop
    /// that reads a lent span and hands the window over too (the bytes land twice); an offset that does not advance
    /// past a lent span.
    #[test]
    fn an_export_lands_in_the_image_itself_where_the_sink_lends_it() {
        let length = 2 * PREFIX_TRANSFER_WINDOW_BYTES + 5;
        let expected: Vec<u8> = (0..length).map(byte).collect();
        for (lends_from, lent, windows) in [(0, 3, 0), (usize::MAX, 0, 3), (1, 2, 1)] {
            let mut sink = Sink::of(length, lends_from);
            let exported = export_windows(&mut sink, length as u64, length, device(length as u64));
            assert!(exported.unwrap(), "exported (lends from {lends_from})");
            assert_eq!((sink.lent, sink.windows), (lent, windows));
            assert!(
                sink.image.whole().unwrap().into_vec() == expected,
                "the image's bytes"
            );
        }
    }

    /// **An export that stops is no image**: a device whose answer is not the image's length (the seat moved since
    /// the query), and a sink that gives a lent span up, each end the export `false`, and the image kept so far is
    /// not whole.
    ///
    /// **Mutation caught:** a short image handed to the tier as whole (`WholeImage::whole` answering its buffer
    /// with bytes never written); an export that goes on after the sink gave the image up.
    #[test]
    fn an_export_that_stops_leaves_no_whole_image() {
        let length = 2 * PREFIX_TRANSFER_WINDOW_BYTES + 5;
        let mut moved = Sink::of(length, 0);
        let mut calls = 0;
        let exported = export_windows(&mut moved, length as u64, length, |_, _| {
            calls += 1;
            Ok(if calls == 2 { 7 } else { length as u64 })
        });
        assert!(!exported.unwrap());
        assert_eq!(
            (calls, moved.lent),
            (2, 1),
            "it stopped at the second window"
        );
        assert!(moved.image.whole().is_none());
        let mut gave_up = Sink::of(length, 0);
        gave_up.refuses_at = Some(2);
        let mut calls = 0;
        let exported = export_windows(&mut gave_up, length as u64, length, |_, _| {
            calls += 1;
            Ok(length as u64)
        });
        assert!(!exported.unwrap());
        assert_eq!(
            calls, 2,
            "no window is read after the sink gave the image up"
        );
        assert!(gave_up.image.whole().is_none());
    }

    /// **A whole image never lends or takes a byte past its end.**
    ///
    /// **Mutation caught:** a span lent past the image (a panic on the slice, or bytes written past it).
    #[test]
    fn a_whole_image_ends_at_its_length() {
        let mut image = WholeImage::of(8).unwrap();
        assert!(image.lend(9).is_none());
        assert_eq!(image.lend(6).map(|span| span.len()), Some(6));
        assert!(image.lent(6));
        assert!(!image.window(&[1, 2, 3]), "three bytes where two are left");
        assert!(!image.lent(3));
        assert!(image.window(&[1, 2]));
        assert_eq!(
            image.whole().unwrap().into_vec(),
            vec![0, 0, 0, 0, 0, 0, 1, 2]
        );
    }

    /// Writers over `count` regions of `size` bytes each.
    fn chunks_of(count: usize, size: u64) -> Vec<RegionWriter> {
        (0..count)
            .map(|_| {
                let mut region = std::sync::Arc::new(
                    tenta_device::plugin::ffi::TransferRegion::zeroed(size).unwrap(),
                );
                RegionWriter::lend(&mut region).unwrap()
            })
            .collect()
    }

    /// **An image in the move pool's chunks is the same image**: a span is lent inside a chunk and never across two, a
    /// window handed over crosses, the last chunk is used in part, and the whole image is the chunks themselves as the
    /// regions a tier keeps, byte for byte; chunks that cannot hold the image, or one more than it needs, are no image.
    ///
    /// **Mutation caught:** a span lent across the chunk's end (`rest_of_piece` answering to the image's end) panics in
    /// the slice, and a `window` that stops at the chunk's end leaves the image short (`whole` answers `None`).
    #[test]
    fn an_image_in_chunks_is_lent_inside_a_chunk_and_copied_across_two() {
        let expected: Vec<u8> = (0..20_000_u32).map(|at| (at % 251) as u8).collect();
        let mut image = WholeImage::in_chunks(chunks_of(3, 8192), expected.len()).unwrap();
        assert!(image.in_chunks_held());
        // 6,000 bytes lent inside the first chunk
        image.lend(6000).unwrap().copy_from_slice(&expected[..6000]);
        assert!(image.lent(6000));
        // the next 6,000 would cross into the second chunk: not lent, copied across by `window`
        assert!(image.lend(6000).is_none());
        assert!(image.window(&expected[6000..12_000]));
        // inside the second chunk again, then the last chunk in part
        image
            .lend(4384)
            .unwrap()
            .copy_from_slice(&expected[12_000..16_384]);
        assert!(image.lent(4384));
        assert!(
            image.lend(3617).is_none(),
            "a span past the image's end was lent"
        );
        assert!(
            !image.window(&[0; 3617]),
            "a window past the image's end was taken"
        );
        image
            .lend(3616)
            .unwrap()
            .copy_from_slice(&expected[16_384..]);
        assert!(image.lent(3616));
        let whole = image.whole().unwrap();
        assert!(whole.in_regions_held());
        assert_eq!(whole.regions().len(), 3);
        assert!(whole.to_vec() == expected, "the image's bytes");
        // short of the image, or a chunk that would hold none of it: no image
        assert!(WholeImage::in_chunks(chunks_of(2, 8192), 20_000).is_none());
        assert!(WholeImage::in_chunks(chunks_of(4, 8192), 20_000).is_none());
        assert!(WholeImage::in_chunks(Vec::new(), 0).is_none());
        // an image given up gives its chunks back unlent
        let mut region =
            std::sync::Arc::new(tenta_device::plugin::ffi::TransferRegion::zeroed(4096).unwrap());
        let short =
            WholeImage::in_chunks(vec![RegionWriter::lend(&mut region).unwrap()], 4096).unwrap();
        assert!(short.whole().is_none());
        assert!(
            RegionWriter::lend(&mut region).is_some(),
            "the chunk stayed lent"
        );
    }
}
