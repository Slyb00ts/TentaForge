// =============================================================================
// File: table.rs
// Description: The n-gram table of Qwen3.8-Flash-Next as the converted artifact describes it: the derived sub-table sizes, offsets and hash multipliers the source's buffers must equal, the registered row encodings (BF16 and Q4_0 read now, Q8_0, Q5_1 and IQ4_NL named for the published files), one record per shard of each variant (file, offset, rows, stride, the leaf tree of its page-aligned region), and the 64-bit keyed page check a reader computes at load.
// Example: let derived = NgramDerivation::of_flash_next(); let check = page_check(&key, &page);
// =============================================================================

//! **Read in place** (owner decision 4 of 2026-11-12, ADR-0068 §12). The converter copies no BF16
//! table row: it records where each of the source's 128 table shards lies in its pinned file — the
//! file, its SHA-256, the first byte, the rows, the stride — and the SHA-256 leaf tree
//! (`tentaforge-model-tensor/2`, 1 MiB leaves) of the shard's **page-aligned region** (the 4 KiB
//! pages of the file the shard touches), so the load verifies exactly the bytes a page read can
//! return. The 4-bit form is a file of its own beside the frozen file (`Q4_0` rows, 90 bytes a
//! row), recorded the same way, so the planner chooses between the two.
//!
//! **The page check** (ADR-0068 §12) is a reader's, not the converter's: while the load verifies a
//! region's leaves it computes, for every 4 KiB page of the region, `SipHash-2-4(key, page)` under
//! a key drawn per process, and a page read later is checked against its word. The key never
//! leaves the process, so a word cannot be forged from outside it; the leaves are what binds the
//! bytes to the pinned file. [`page_check`] and [`page_checks`] are that function.
//!
//! **Row encodings** are `tenta-ngram`'s registry ([`RowEncoding`]): BF16, `Q4_0`, `Q8_0`, `Q5_1`,
//! `IQ4_NL` (the published table files) and the plain floats, each with its exact decoder.

use sha2::{Digest, Sha256};

/// The 4 KiB page an `O_DIRECT` read moves: what one page check covers, and what an expert unit is
/// padded to so it starts and ends on one in every home.
pub const DIRECT_PAGE_BYTES: u64 = 4096;

/// **The n-gram table's derivation** (`Qwen4ExpTextNGramEmbedding`, F0 note §5.2): sub-table `h`
/// (bigram heads first) has the `(h + 1)`-th prime above `base - 1` rows at the running offset,
/// the table is padded to a multiple of `divisor` rows, and the hash multipliers are
/// `_build_layer_multipliers`'.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramDerivation {
    pub sizes: Vec<u64>,
    pub offsets: Vec<u64>,
    pub multipliers: Vec<u64>,
    /// The padded row count.
    pub rows: u64,
}

impl NgramDerivation {
    /// The table of PLE layer `ple_index` for a vocabulary of `vocab` ids: `heads` sub-tables,
    /// `order` ids hashed, primes above `base - 1`, padded to `divisor`, multipliers from `seed`, by the
    /// one derivation every road shares (`tenta_ngram::NgramHash::derive`).
    ///
    /// # Panics
    ///
    /// Never for the configuration of a published checkpoint: a count of zero or a base below two is a
    /// caller's error, refused by the shared derivation.
    #[must_use]
    #[allow(
        clippy::expect_used,
        reason = "the converter's own constants, held by its tests"
    )]
    pub fn derive(
        vocab: u64,
        heads: usize,
        order: usize,
        base: u64,
        divisor: u64,
        seed: u64,
        ple_index: u64,
    ) -> Self {
        let config = tenta_ngram::NgramConfig {
            vocabulary: vocab,
            order,
            heads_per_order: heads / order.saturating_sub(1).max(1),
            base,
            divisor,
            seed,
            ple_index,
        };
        let hash =
            tenta_ngram::NgramHash::derive(&config, 0).expect("a converter's table configuration");
        let (multipliers, sizes, offsets) = hash.constants();
        Self {
            sizes: sizes.to_vec(),
            offsets: offsets.to_vec(),
            multipliers: multipliers
                .iter()
                .map(|value| value.cast_unsigned())
                .collect(),
            rows: hash.table_rows(),
        }
    }

    /// The published model's table (`config.json`: vocabulary 248,320, 16 heads, trigrams, base
    /// 20,000,000, divisor 128, seed 1234, the first PLE layer).
    #[must_use]
    pub fn of_flash_next() -> Self {
        Self::derive(248_320, 16, 3, 20_000_000, 128, 1234, 0)
    }
}

/// **A registered encoding of one table row** (owner decision 4: the table is served in the
/// published row formats as they are): the shared crate's one registry and its exact decoders.
pub use tenta_ngram::RowEncoding;

/// **Where one shard of one table variant lies**, as the artifact records it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardRecord {
    pub encoding: RowEncoding,
    /// The shard's index along the table's rows (`rows * shard` is its first row).
    pub shard: u32,
    /// The file, relative to its directory (the source directory for BF16, the artifact's for the
    /// converted rows).
    pub file: String,
    /// The SHA-256 of the whole file.
    pub file_sha256: [u8; 32],
    /// The shard's first byte in the file.
    pub offset: u64,
    pub rows: u64,
    /// Bytes from one row to the next.
    pub stride: u64,
    /// The first byte of the page-aligned region the shard touches, and its length.
    pub region_offset: u64,
    pub region_length: u64,
    /// The `tentaforge-model-tensor/2` digest over the region's 1 MiB leaves.
    pub region_tree: [u8; 32],
}

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn unhex(text: &str) -> Option<[u8; 32]> {
    if text.len() != 64 {
        return None;
    }
    let mut digest = [0_u8; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(text.get(2 * index..2 * index + 2)?, 16).ok()?;
    }
    Some(digest)
}

impl ShardRecord {
    /// The page-aligned region `[floor(offset), ceil(offset + rows * stride))` within a file of
    /// `file_len` bytes.
    #[must_use]
    pub fn region(offset: u64, length: u64, file_len: u64) -> (u64, u64) {
        let start = offset / DIRECT_PAGE_BYTES * DIRECT_PAGE_BYTES;
        let end = (offset + length).div_ceil(DIRECT_PAGE_BYTES) * DIRECT_PAGE_BYTES;
        (start, end.min(file_len) - start)
    }

    /// The record as one line of the artifact's `qwen4exp.ngram.shards` array.
    #[must_use]
    pub fn line(&self) -> String {
        format!(
            "encoding={} shard={} file={} file_sha256={} offset={} rows={} stride={} \
             region_offset={} region_length={} region_tree={}",
            self.encoding.name(),
            self.shard,
            self.file,
            hex(&self.file_sha256),
            self.offset,
            self.rows,
            self.stride,
            self.region_offset,
            self.region_length,
            hex(&self.region_tree)
        )
    }

    /// Reads a record back from [`Self::line`]'s text; `None` for anything else.
    #[must_use]
    pub fn parse(line: &str) -> Option<Self> {
        let mut fields = std::collections::BTreeMap::new();
        for field in line.split(' ') {
            let (key, value) = field.split_once('=')?;
            if fields.insert(key, value).is_some() {
                return None;
            }
        }
        let number = |key: &str| fields.get(key)?.parse::<u64>().ok();
        let record = Self {
            encoding: RowEncoding::from_name(fields.get("encoding")?)?,
            shard: u32::try_from(number("shard")?).ok()?,
            file: (*fields.get("file")?).to_owned(),
            file_sha256: unhex(fields.get("file_sha256")?)?,
            offset: number("offset")?,
            rows: number("rows")?,
            stride: number("stride")?,
            region_offset: number("region_offset")?,
            region_length: number("region_length")?,
            region_tree: unhex(fields.get("region_tree")?)?,
        };
        (fields.len() == 10 && record.line() == line).then_some(record)
    }
}

/// **The region's tree digest** over its 1 MiB leaves, hashed on `threads` threads.
///
/// # Errors
///
/// A region too large for this host.
pub fn region_tree(region: &[u8], threads: usize) -> Result<[u8; 32], String> {
    let leaves = tenta_execution_artifact::chunk_leaves_parallel(region, threads);
    let node = tenta_execution_artifact::tensor_tree_hash(region.len() as u64, &leaves)
        .map_err(|error| error.to_string())?;
    Ok(*node.digest())
}

/// **SipHash-2-4** of `bytes` under the 128-bit `key` (Aumasson and Bernstein, the reference's
/// little-endian key and message words; its 64-bit output).
#[must_use]
pub fn page_check(key: &[u8; 16], bytes: &[u8]) -> u64 {
    let k0 = u64::from_le_bytes(key[..8].try_into().unwrap_or_default());
    let k1 = u64::from_le_bytes(key[8..].try_into().unwrap_or_default());
    let mut v = [
        k0 ^ 0x736f_6d65_7073_6575,
        k1 ^ 0x646f_7261_6e64_6f6d,
        k0 ^ 0x6c79_6765_6e65_7261,
        k1 ^ 0x7465_6462_7974_6573,
    ];
    let round = |v: &mut [u64; 4]| {
        v[0] = v[0].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(13) ^ v[0];
        v[0] = v[0].rotate_left(32);
        v[2] = v[2].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(16) ^ v[2];
        v[0] = v[0].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(21) ^ v[0];
        v[2] = v[2].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(17) ^ v[2];
        v[2] = v[2].rotate_left(32);
    };
    let (words, tail) = bytes.as_chunks::<8>();
    for word in words {
        let m = u64::from_le_bytes(*word);
        v[3] ^= m;
        round(&mut v);
        round(&mut v);
        v[0] ^= m;
    }
    let mut last = [0_u8; 8];
    for (slot, byte) in last.iter_mut().zip(tail) {
        *slot = *byte;
    }
    last[7] = bytes.len() as u8;
    let m = u64::from_le_bytes(last);
    v[3] ^= m;
    round(&mut v);
    round(&mut v);
    v[0] ^= m;
    v[2] ^= 0xff;
    for _ in 0..4 {
        round(&mut v);
    }
    v[0] ^ v[1] ^ v[2] ^ v[3]
}

/// **The check word of every 4 KiB page of a region** (the last page may be short), in order.
#[must_use]
pub fn page_checks(key: &[u8; 16], region: &[u8]) -> Vec<u64> {
    region
        .chunks(DIRECT_PAGE_BYTES as usize)
        .map(|page| page_check(key, page))
        .collect()
}

/// The SHA-256 of a byte string, as a record's digest.
#[must_use]
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The derivation is the checkpoint's**: the sizes, offsets and multipliers the F0 note lists
    /// (and the oracle checks the source's three `I64` buffers against), and 320,001,536 rows.
    #[test]
    fn the_derivation_is_the_published_tables() {
        let derived = NgramDerivation::of_flash_next();
        assert_eq!(
            derived.multipliers,
            vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        assert_eq!(
            derived.sizes,
            vec![
                20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
                20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
                20_000_161, 20_000_171
            ]
        );
        assert_eq!(derived.offsets[1], 20_000_003);
        assert_eq!(derived.offsets[15], 300_001_275);
        assert_eq!(derived.rows, 320_001_536);
        assert_eq!(derived.rows % 128, 0);
        assert_eq!(derived.rows / 128, 2_500_012);
    }

    /// **SipHash-2-4's published vectors** (the reference implementation's `vectors.h`, key
    /// `00..0f`, message `00..(n-1)`): lengths 0, 7, 8 and 15 cover the tail and whole words.
    #[test]
    fn the_page_check_is_siphash_2_4() {
        let key: [u8; 16] = std::array::from_fn(|index| index as u8);
        let message: Vec<u8> = (0..64_u8).collect();
        assert_eq!(page_check(&key, &message[..0]), 0x726f_db47_dd0e_0e31);
        assert_eq!(page_check(&key, &message[..1]), 0x74f8_39c5_93dc_67fd);
        assert_eq!(page_check(&key, &message[..8]), 0x93f5_f579_9a93_2462);
        assert_eq!(page_check(&key, &message[..15]), 0xa129_ca61_49be_45e5);
        let page = vec![0x5a_u8; 4096];
        let mut flipped = page.clone();
        flipped[4095] ^= 1;
        assert_ne!(page_check(&key, &page), page_check(&key, &flipped));
        let mut other = key;
        other[0] ^= 1;
        assert_ne!(page_check(&key, &page), page_check(&other, &page));
        assert_eq!(page_checks(&key, &[0_u8; 4097]).len(), 2);
    }

    /// **Every registered encoding names its row size** and reads back from its name; the decoders
    /// are the shared crate's, held by its own tests.
    #[test]
    fn the_row_encodings_are_registered() {
        let bytes: Vec<usize> = [
            RowEncoding::Bf16,
            RowEncoding::Q4_0,
            RowEncoding::Q8_0,
            RowEncoding::Q5_1,
            RowEncoding::Iq4Nl,
        ]
        .iter()
        .map(|encoding| encoding.row_bytes(160).expect("whole blocks"))
        .collect();
        assert_eq!(bytes, vec![320, 90, 170, 120, 90]);
        for encoding in RowEncoding::ALL {
            assert_eq!(RowEncoding::from_name(&encoding.name()), Some(encoding));
        }
        let mut out = vec![0.0_f32; 160];
        let q4 = [
            0x00, 0x3c, 0x9a, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let row: Vec<u8> = q4.repeat(5);
        RowEncoding::Q4_0.decode(&row, &mut out).expect("a row");
        assert_eq!((out[0], out[16], out[1]), (2.0, 1.0, -8.0));
        assert!(RowEncoding::Q4_0.decode(&row[1..], &mut out).is_err());
    }

    /// A record reads back from its line, and nothing else does.
    #[test]
    fn a_shard_record_reads_back_from_its_line() {
        let (region_offset, region_length) = ShardRecord::region(5000, 800_003_840, 3_200_016_000);
        assert_eq!(region_offset, 4096);
        assert_eq!((region_offset + region_length) % 4096, 0);
        let record = ShardRecord {
            encoding: RowEncoding::Bf16,
            shard: 9,
            file: "model-00007-of-00131.safetensors".to_owned(),
            file_sha256: [7; 32],
            offset: 5000,
            rows: 2_500_012,
            stride: 320,
            region_offset,
            region_length,
            region_tree: [9; 32],
        };
        assert_eq!(ShardRecord::parse(&record.line()), Some(record.clone()));
        let line = record.line();
        assert_eq!(ShardRecord::parse(&line.replace("bf16", "bf17")), None);
        assert_eq!(ShardRecord::parse(&format!("{line} extra=1")), None);
        assert_eq!(ShardRecord::parse(&line.replace("rows=", "rows=+")), None);
    }
}
