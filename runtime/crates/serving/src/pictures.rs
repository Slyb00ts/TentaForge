// =============================================================================
// File: pictures.rs
// Description: A request's pictures, decoded and cut into the vision tower's patch rows once a request: on the thread that
//              read the request while the loop serves others, and kept within one bound until the tower has read them.
// Example: let reader = PictureReader::of(ImageReader::QwenVl); let pictures = reader.of_request(&request)?;
// =============================================================================

//! **Why off the loop** (TF-P02-142). A picture of 12,100 patches is decoded and cut in 30 ms on the GB10, and the loop did
//! it at the request's admission, again each time a request that waits for room was asked. Every decoding client waited
//! behind it: 227 ms between two rounds as 32 clients arrived at once.
//!
//! **Who reads them.** A gatherer, for a request that arrives while the loop holds another
//! ([`crate::keepalive::LoopHold`]) and whose credential the model's prompt maker takes: one request's pictures at a time,
//! as one picture is already cut on several threads. The loop itself, for a request that found it idle, and for one whose
//! pictures are more than the bound. A refusal is the loop's to give, in its order; one a gatherer met rides with the
//! request, so a broken picture is decoded once.
//!
//! **How long they are held.** With the request while it waits, then with its generation until the tower has read the last
//! ([`Pictures`]). [`MAX_PICTURE_BYTES`] bounds the sum over a served model's requests, and the start counts it in host
//! memory. A gatherer waits for its room; the loop never does, and keeps nothing where there is none.

use crate::error::ServingResult;
use crate::gather::{ByteHold, GatheredBytes};
use crate::image_input::{ImageReader, PreparedImage};
use crate::request::ServingRequest;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

/// **The most bytes of decoded pictures a served model holds for its requests**: nine of the largest a tower here reads
/// (12,100 patches, 28 MB), or twenty-one of a page of 1,176 by 868 pixels.
pub const MAX_PICTURE_BYTES: u64 = 256 << 20;

/// How often a gatherer looks again for room.
const LOOK: Duration = Duration::from_millis(1);

/// **How a served model's pictures are read and how many bytes of them are held**, shared by its entry, its replicas'
/// and its prompt maker.
#[derive(Clone, Debug)]
pub struct PictureReader {
    reader: ImageReader,
    held: GatheredBytes,
    /// One request's pictures at a time are cut off the loop.
    cutting: Arc<Mutex<()>>,
}

/// The pictures of one request, in prompt order, and their bytes of the bound.
#[derive(Debug)]
pub struct Pictures {
    pub(crate) images: Vec<PreparedImage>,
    reader: ImageReader,
    /// None for pictures past the bound, which their one preparation holds alone.
    hold: Option<ByteHold>,
}

impl PictureReader {
    #[must_use]
    pub fn of(reader: ImageReader) -> Self {
        Self::bounded(reader, MAX_PICTURE_BYTES)
    }

    pub(crate) fn bounded(reader: ImageReader, most: u64) -> Self {
        Self {
            reader,
            held: GatheredBytes::new(most),
            cutting: Arc::default(),
        }
    }

    /// How one picture is read.
    #[must_use]
    pub const fn image(&self) -> &ImageReader {
        &self.reader
    }

    /// The bytes held now.
    #[cfg(test)]
    pub(crate) fn held(&self) -> u64 {
        self.held.held()
    }

    /// **The pictures of `request`**, `None` where it has none: those it carries, else read here and left with it where the
    /// bound has room.
    ///
    /// # Errors
    /// Bytes that are no picture, or one the tower's processor refuses.
    pub fn of_request(&self, request: &ServingRequest) -> ServingResult<Option<Arc<Pictures>>> {
        match request.pictures() {
            Some(Ok(own)) if own.reader == self.reader => return Ok(Some(own)),
            Some(Err(refusal)) => return Err(refusal),
            _ => {}
        }
        let Some(bytes) = self.bytes_of(request)? else {
            return Ok(None);
        };
        let hold = self.held.reserve(bytes);
        let own = Arc::new(self.cut(request, hold)?);
        if own.hold.is_some() {
            request.keep_pictures(Ok(Arc::clone(&own)));
        }
        Ok(Some(own))
    }

    /// **Reads `request`'s pictures ahead of the loop** and leaves them with it, waiting for room in the bound until
    /// `closing`. Pictures that would never fit and those refused by their headers are the loop's.
    pub(crate) fn read_ahead(&self, request: &ServingRequest, closing: &AtomicBool) {
        let Ok(Some(bytes)) = self.bytes_of(request) else {
            return;
        };
        if bytes > self.held.limit() {
            return;
        }
        // held while it waits for room too, so smaller pictures behind it never keep a larger one waiting
        let _one = self.cutting.lock().unwrap_or_else(PoisonError::into_inner);
        let hold = loop {
            if closing.load(Ordering::SeqCst) {
                return;
            }
            if let Some(hold) = self.held.reserve(bytes) {
                break hold;
            }
            std::thread::sleep(LOOK);
        };
        request.keep_pictures(self.cut(request, Some(hold)).map(Arc::new));
    }

    /// The bytes the pictures of `request` take once cut, by their headers alone; `None` for a request without one.
    fn bytes_of(&self, request: &ServingRequest) -> ServingResult<Option<u64>> {
        let mut own = encoded(request).peekable();
        if own.peek().is_none() {
            return Ok(None);
        }
        own.map(|image| self.reader.patch_bytes(image))
            .sum::<ServingResult<u64>>()
            .map(Some)
    }

    fn cut(&self, request: &ServingRequest, hold: Option<ByteHold>) -> ServingResult<Pictures> {
        let images = encoded(request)
            .map(|image| self.reader.prepare(image))
            .collect::<ServingResult<_>>()?;
        Ok(Pictures {
            images,
            reader: self.reader,
            hold,
        })
    }
}

/// The encoded pictures of `request`, in prompt order.
fn encoded(request: &ServingRequest) -> impl Iterator<Item = &[u8]> {
    let turns = request.turns().iter();
    turns
        .flat_map(|turn| &turn.images)
        .map(|image| image.bytes.as_slice())
}
