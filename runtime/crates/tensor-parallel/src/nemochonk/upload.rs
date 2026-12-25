// =============================================================================
// File: upload.rs
// Description: Authenticate Nano component writes before rank-local placement.
// Example: let (layout, arenas) = upload.finish()?;
// =============================================================================
use super::{NanoRankLayout, refuse, turned::TurnedBanks};
use crate::TensorParallelResult;
use tenta_core_types::ContentHash;
use tenta_execution_artifact::{
    COMPONENT_CONSTANTS, COMPONENT_METADATA, COMPONENT_WEIGHTS, ExecutionManifest, LeafLedger,
    LineOrder, MAX_CHUNK_BYTES, ResidentMetadata, ResidentMetadataContext, chunk_hash,
};

/// One private set of destinations. The allocating closure must bind its
/// reservation to the selected ranks. Any write failure invalidates the load.
pub struct NanoUpload<'a, A, W> {
    layout: NanoRankLayout,
    arenas: A,
    writer: W,
    pending: [LeafLedger; 2],
    banks: TurnedBanks,
    metadata: &'a [u8],
    section: (u32, u64),
    cursor: usize,
    poisoned: bool,
}

impl<'a, A, W: FnMut(&mut A, usize, u64, &[u8]) -> Result<(), String>> NanoUpload<'a, A, W> {
    /// Validate the independent load pin, metadata and topology before
    /// requesting any device allocations. Keep the destinations private.
    pub fn open(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &'a [u8],
        limits: &[u64],
        writer: W,
        allocate: impl FnOnce(&NanoRankLayout) -> Result<A, String>,
    ) -> TensorParallelResult<Self> {
        let cut = |manifest: &ExecutionManifest| NanoRankLayout::new(manifest, limits);
        Self::open_with(context, address, metadata, cut, writer, allocate)
    }

    /// [`Self::open`] over the layout that `cut` makes of the checked manifest.
    pub fn open_with(
        context: &ResidentMetadataContext<'_>,
        address: &ContentHash,
        metadata: &'a [u8],
        cut: impl FnOnce(&ExecutionManifest) -> TensorParallelResult<NanoRankLayout>,
        writer: W,
        allocate: impl FnOnce(&NanoRankLayout) -> Result<A, String>,
    ) -> TensorParallelResult<Self> {
        let manifest = context
            .manifest
            .ok_or_else(|| refuse("missing Nano manifest"))?;
        if &manifest
            .content_address()
            .map_err(|e| refuse(&e.to_string()))?
            != address
        {
            return Err(refuse("wrong Nano content address"));
        }
        ResidentMetadata::decode(metadata, context).map_err(|e| refuse(&e.to_string()))?;
        let layout = cut(manifest)?;
        let [section] = manifest.sections.as_slice() else {
            return Err(refuse("invalid Nano section count"));
        };
        let [weights, constants] =
            [0, 1].map(|s| LeafLedger::of_span(manifest, s).map_err(|e| refuse(&e.to_string())));
        let pending = [weights?, constants?];
        let banks = TurnedBanks::of(manifest, &layout)?;
        let arenas = allocate(&layout).map_err(|e| refuse(&e))?;
        Ok(Self {
            layout,
            arenas,
            writer,
            pending,
            banks,
            metadata,
            section: (section.span, section.offset),
            cursor: 0,
            poisoned: false,
        })
    }

    /// Turn the banks of [`super::nano_turns`] by columns on their way to the cards, with the lines in the order that the
    /// backend's products read. It is chosen before the first chunk of the weights.
    #[must_use]
    pub fn turning(mut self, order: LineOrder) -> Self {
        self.banks.order = Some(order);
        self
    }

    /// End the metadata phase before returning from a plugin write callback.
    /// The remaining writes need only the layout and the two leaf ledgers.
    /// The writer and arena keep their own lifetimes. No chunk pointer escapes.
    pub fn into_payload(self) -> TensorParallelResult<NanoUpload<'static, A, W>> {
        if self.poisoned || self.metadata.is_empty() || self.cursor != self.metadata.len() {
            return Err(refuse("invalid Nano metadata transition"));
        }
        Ok(NanoUpload {
            layout: self.layout,
            arenas: self.arenas,
            writer: self.writer,
            pending: self.pending,
            banks: self.banks,
            metadata: &[],
            section: self.section,
            cursor: 0,
            poisoned: false,
        })
    }

    /// Check the ABI write and its exact manifest range before the first
    /// destination callback. Metadata is consecutive in component order.
    /// No failed or partially written load may be resumed or sealed.
    pub fn put(
        &mut self,
        component: u32,
        offset: u64,
        bytes: &[u8],
        hash: &ContentHash,
    ) -> TensorParallelResult<()> {
        if std::mem::replace(&mut self.poisoned, true) {
            return Err(refuse("poisoned Nano upload"));
        }
        if bytes.is_empty() || bytes.len() > MAX_CHUNK_BYTES {
            return Err(refuse("invalid Nano chunk length"));
        }
        let (span, start, verified) = match component {
            COMPONENT_METADATA => {
                let end = self
                    .cursor
                    .checked_add(bytes.len())
                    .ok_or_else(|| refuse("Nano metadata overflow"))?;
                if offset != self.cursor as u64
                    || self.metadata.get(self.cursor..end) != Some(bytes)
                    || &chunk_hash(bytes).map_err(|e| refuse(&e.to_string()))? != hash
                {
                    return Err(refuse("wrong Nano metadata chunk"));
                }
                let start = self
                    .section
                    .1
                    .checked_add(offset)
                    .ok_or_else(|| refuse("Nano metadata offset overflow"))?;
                self.cursor = end;
                (self.section.0, start, None)
            }
            COMPONENT_CONSTANTS | COMPONENT_WEIGHTS => {
                let span = usize::from(component == COMPONENT_CONSTANTS);
                let ledger = self
                    .pending
                    .get_mut(span)
                    .ok_or_else(|| refuse("invalid Nano span"))?;
                let range = ledger
                    .locate(offset, bytes.len() as u64)
                    .map_err(|e| refuse(&format!("Nano range {e:?}")))?;
                if component == COMPONENT_CONSTANTS {
                    ledger.verify_flat(range, bytes, hash)
                } else {
                    ledger.verify(range, bytes, hash)
                }
                .map_err(|e| refuse(&format!("Nano payload {e:?}")))?;
                (span as u32, offset, Some((ledger, range)))
            }
            _ => return Err(refuse("unknown Nano component")),
        };
        let mut write = |at: u64, bytes: &[u8]| {
            let put = |rank, at, part: &[u8]| (self.writer)(&mut self.arenas, rank, at, part);
            self.layout.write_verified(span, at, bytes, put)
        };
        if component == COMPONENT_WEIGHTS {
            self.banks.write(start, bytes, write)
        } else {
            write(start, bytes)
        }
        .map_err(|e| refuse(&e))?;
        if let Some((ledger, range)) = verified {
            ledger.mark(range);
        }
        self.poisoned = false;
        Ok(())
    }

    /// Transfer the exact layout with its destinations after full coverage.
    pub fn finish(self) -> TensorParallelResult<(NanoRankLayout, A)> {
        if self.poisoned
            || self.cursor != self.metadata.len()
            || !self.pending.iter().all(LeafLedger::is_complete)
            || !self.banks.is_whole()
        {
            return Err(refuse("incomplete Nano upload"));
        }
        Ok((self.layout, self.arenas))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_execution_artifact::{chunk_leaves, write_tree_hash};
    type Copies = Vec<(usize, u64, Vec<u8>)>;
    type Write = fn(&mut Copies, usize, u64, &[u8]) -> Result<(), String>;
    const WEIGHTS: &[u8] = b"abcdefgh";
    const CONSTANTS: &[u8] = b"xyz";
    const HEADER: &[u8] = b"header";
    fn record(out: &mut Copies, rank: usize, start: u64, bytes: &[u8]) -> Result<(), String> {
        out.push((rank, start, bytes.to_owned()));
        Ok(())
    }
    fn upload(writer: Write) -> NanoUpload<'static, Copies, Write> {
        NanoUpload {
            layout: NanoRankLayout::upload_fixture(),
            arenas: Vec::new(),
            writer,
            pending: [WEIGHTS, CONSTANTS].map(|b| {
                LeafLedger::from_tensors(b.len() as u64, &[(0, b.len() as u64, chunk_leaves(b))])
                    .unwrap()
            }),
            banks: TurnedBanks::default(),
            metadata: HEADER,
            section: (1, 64),
            cursor: 0,
            poisoned: false,
        }
    }
    fn weights() -> ContentHash {
        write_tree_hash(8, &chunk_leaves(WEIGHTS)).unwrap()
    }
    #[test]
    fn only_a_complete_metadata_write_releases_the_callback_borrow() {
        let header = HEADER.to_vec();
        let start = || {
            let mut u = upload(record);
            u.metadata = &header;
            u
        };
        let mut partial = start();
        partial
            .put(
                COMPONENT_METADATA,
                0,
                &header[..2],
                &chunk_hash(&header[..2]).unwrap(),
            )
            .unwrap();
        assert!(partial.into_payload().is_err());
        let complete = || {
            let mut u = start();
            u.put(
                COMPONENT_METADATA,
                0,
                &header,
                &chunk_hash(&header).unwrap(),
            )
            .unwrap();
            u
        };
        let mut failed = complete();
        assert!(
            failed
                .put(COMPONENT_WEIGHTS, 1, WEIGHTS, &weights())
                .is_err()
        );
        assert!(failed.into_payload().is_err());
        assert!(complete().into_payload().unwrap().into_payload().is_err());
        let mut repeated = complete().into_payload().unwrap();
        assert!(
            repeated
                .put(
                    COMPONENT_METADATA,
                    0,
                    &header,
                    &chunk_hash(&header).unwrap()
                )
                .is_err()
        );
        assert_eq!(repeated.arenas.len(), 1);
        assert!(repeated.finish().is_err());
        let mut u = complete().into_payload().unwrap();
        drop(header);
        u.put(
            COMPONENT_CONSTANTS,
            0,
            CONSTANTS,
            &chunk_hash(CONSTANTS).unwrap(),
        )
        .unwrap();
        u.put(COMPONENT_WEIGHTS, 0, WEIGHTS, &weights()).unwrap();
        let (_, writes) = u.finish().unwrap();
        assert_eq!(writes.len(), 4);
        assert_eq!(writes[0], (0, 512, HEADER.to_vec()));
    }

    #[test]
    fn sealed_rank_copies_follow_receipts_and_section_offsets() {
        let mut u = upload(record);
        for (offset, block) in [(0, &HEADER[..2]), (2, &HEADER[2..])] {
            u.put(
                COMPONENT_METADATA,
                offset,
                block,
                &chunk_hash(block).unwrap(),
            )
            .unwrap();
        }
        u.put(
            COMPONENT_CONSTANTS,
            0,
            CONSTANTS,
            &chunk_hash(CONSTANTS).unwrap(),
        )
        .unwrap();
        u.put(COMPONENT_WEIGHTS, 0, WEIGHTS, &weights()).unwrap();
        let (layout, copies) = u.finish().unwrap();
        assert_eq!(layout.arena_bytes(), [518, 5]);
        assert_eq!(
            copies,
            [
                (0, 512, b"he".to_vec()),
                (0, 514, b"ader".to_vec()),
                (0, 256, CONSTANTS.to_vec()),
                (0, 0, b"abc".to_vec()),
                (1, 0, b"defgh".to_vec())
            ]
        );
    }
    #[test]
    fn wrong_components_ranges_and_hashes_poison_before_copy() {
        for (component, offset, data, hash) in [
            (99, 0, WEIGHTS, weights()),
            (COMPONENT_METADATA, 1, HEADER, chunk_hash(HEADER).unwrap()),
            (COMPONENT_CONSTANTS, 0, b"abc", chunk_hash(b"abc").unwrap()),
            (COMPONENT_WEIGHTS, 0, WEIGHTS, chunk_hash(WEIGHTS).unwrap()),
            (COMPONENT_WEIGHTS, 0, b"", weights()),
            (COMPONENT_WEIGHTS, u64::MAX, WEIGHTS, weights()),
        ] {
            let mut u = upload(record);
            assert!(u.put(component, offset, data, &hash).is_err());
            assert!(u.put(COMPONENT_WEIGHTS, 0, WEIGHTS, &weights()).is_err());
            assert!(u.arenas.is_empty());
            assert!(u.finish().is_err());
        }
    }
    #[test]
    fn failed_second_rank_and_duplicate_cannot_be_sealed() {
        let mut u = upload(|out, r, o, b| {
            if r == 1 {
                Err("injected".into())
            } else {
                record(out, r, o, b)
            }
        });
        assert!(u.put(COMPONENT_WEIGHTS, 0, WEIGHTS, &weights()).is_err());
        assert_eq!(u.arenas.len(), 1);
        assert!(!u.pending.first().unwrap().is_complete());
        assert!(u.finish().is_err());
        let mut u = upload(record);
        u.put(COMPONENT_WEIGHTS, 0, WEIGHTS, &weights()).unwrap();
        assert!(u.put(COMPONENT_WEIGHTS, 0, WEIGHTS, &weights()).is_err());
        assert_eq!(u.arenas.len(), 2);
        assert!(u.finish().is_err());
        assert!(upload(record).finish().is_err());
    }
}
