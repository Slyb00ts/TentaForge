// =============================================================================
// File: nano/embed.rs
// Description: The token embedding rows of a NemoChonk Nano pass, decoded on the host from the sealed arena into the
//              three residual streams, each row from its own stored bytes alone.
// Example: embedding.start_streams(arena.as_bytes(), &tokens, streams, &crew)?;
// =============================================================================

use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, NumericRegistry,
    RegisteredSemanticRef, ScalarByteOrder, decode_block, fp16_to_f32, standard_alias,
};
use tenta_schedule::nemochonk::{Crew, hand_out};

use crate::nano_price::{MODEL_WIDTH, STREAMS};
use crate::refusal::{AppleRefusal, AppleResult};

use super::pass::Stop;
use super::plan::NanoPlace;

/// Bytes of a Q6_K block and of a Q8_0 block.
const Q6_BYTES: usize = 210;
const Q8_BYTES: usize = 34;

/// How the embedding's GGUF type is decoded.
enum Rows {
    F32,
    Bf16,
    Q8,
    /// The type nearly every row of this family's files has, decoded here: a block's three factors hold 11, 7 and 5
    /// significant bits, so both products are exact and the bits are the registry's.
    Q6K,
    /// A block type of 256 values the numeric registry decodes.
    Registry(Box<(NumericRegistry, RegisteredSemanticRef)>),
}

pub(super) struct Embedding {
    place: NanoPlace,
    rows: Rows,
}

/// `bf16` values as `f32`: the upper half of each.
pub(super) fn widened(bytes: &[u8]) -> Vec<f32> {
    let values = bytes.as_chunks::<2>().0.iter();
    values
        .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
        .collect()
}

impl Embedding {
    /// # Errors
    ///
    /// An embedding of a type no decoder here reads, or of a stride that is not its type's.
    pub(super) fn new(place: NanoPlace) -> AppleResult<Self> {
        let refused = |reason: String| {
            AppleRefusal::NotComputed(format!(
                "NemoChonk Nano on the Apple GPU: token_embd.weight: {reason}"
            ))
        };
        let registry = |name: &str| {
            let resolve = || {
                let registry = NumericRegistry::with_standard_formats()?;
                let alias = standard_alias(&registry, name)?;
                let storage = RegisteredSemanticRef::of(registry.resolve(&alias)?)?;
                registry.require_standard_block_storage(&storage, name)?;
                Ok::<_, tenta_quant::NumericError>(Rows::Registry(Box::new((registry, storage))))
            };
            resolve().map_err(|error| refused(error.to_string()))
        };
        let (rows, elements, bytes) = match place.code {
            0 => (Rows::F32, 1, 4),
            30 => (Rows::Bf16, 1, 2),
            8 => (Rows::Q8, 32, Q8_BYTES),
            14 => (Rows::Q6K, K_QUANT_ELEMENTS, Q6_BYTES),
            12 => (registry("gguf-q4-k")?, K_QUANT_ELEMENTS, 144),
            13 => (registry("gguf-q5-k")?, K_QUANT_ELEMENTS, 176),
            23 => (registry("gguf-iq4-xs")?, K_QUANT_ELEMENTS, 136),
            other => return Err(refused(format!("no decoder reads GGUF type {other}"))),
        };
        if place.width != MODEL_WIDTH || place.stride != MODEL_WIDTH / elements * bytes {
            return Err(refused(format!("rows of {} bytes", place.stride)));
        }
        Ok(Self { place, rows })
    }

    /// One stored row as `f32`; `None` for a block the registry refuses.
    fn decode(&self, stored: &[u8], out: &mut [f32; MODEL_WIDTH]) -> Option<()> {
        match &self.rows {
            Rows::F32 => {
                for (value, &bytes) in out.iter_mut().zip(stored.as_chunks::<4>().0) {
                    *value = f32::from_le_bytes(bytes);
                }
            }
            Rows::Bf16 => out.copy_from_slice(&widened(stored)),
            Rows::Q8 => {
                let blocks = stored.as_chunks::<Q8_BYTES>().0.iter();
                for (values, block) in out.as_chunks_mut::<32>().0.iter_mut().zip(blocks) {
                    let scale = fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    for (value, &code) in values.iter_mut().zip(&block[2..]) {
                        *value = scale * f32::from(code as i8);
                    }
                }
            }
            Rows::Q6K => {
                let blocks = stored.as_chunks::<Q6_BYTES>().0.iter();
                let own = out.as_chunks_mut::<K_QUANT_ELEMENTS>().0.iter_mut();
                for (values, block) in own.zip(blocks) {
                    q6_block(block, values);
                }
            }
            Rows::Registry(own) => {
                let (registry, storage) = &**own;
                let stride = self.place.stride / (MODEL_WIDTH / K_QUANT_ELEMENTS);
                let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                    blocks: (MODEL_WIDTH / K_QUANT_ELEMENTS) as u64,
                    input_bytes: stored.len() as u64,
                    output_elements: MODEL_WIDTH as u64,
                });
                let mut bits = [0; K_QUANT_ELEMENTS];
                let own = out.as_chunks_mut::<K_QUANT_ELEMENTS>().0.iter_mut();
                for (values, bytes) in own.zip(stored.chunks_exact(stride)) {
                    let input = BlockInput {
                        bytes,
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    };
                    decode_block(registry, storage, input, &mut bits, &mut budget).ok()?;
                    *values = bits.map(f32::from_bits);
                }
            }
        }
        Some(())
    }

    /// **Starts the streams of a pass**: row `i` of all three is the embedding of token `i`.
    ///
    /// # Errors
    ///
    /// A token past the vocabulary or a slot shorter than the rows, refused; a stored row that is not finite, which has
    /// no number to start from. Nothing of the seat is touched.
    pub(super) fn start_streams(
        &self,
        arena: &[u8],
        tokens: &[u32],
        streams: &mut [u8],
        crew: &impl Crew,
    ) -> Result<(), Stop> {
        const PLANE: usize = MODEL_WIDTH * 4;
        let stored = arena
            .get(self.place.at..self.place.at + self.place.bytes())
            .ok_or(Stop::Refused(AppleRefusal::OutOfRange))?;
        if let Some(token) = tokens.iter().find(|&&t| t as usize >= self.place.rows) {
            return Err(Stop::Refused(AppleRefusal::InputRefused(format!(
                "token {token} is past the vocabulary of {}",
                self.place.rows
            ))));
        }
        let rows = streams
            .get_mut(..tokens.len() * STREAMS * PLANE)
            .ok_or(Stop::Refused(AppleRefusal::OutOfRange))?;
        let parts = rows
            .as_chunks_mut::<{ STREAMS * PLANE }>()
            .0
            .iter_mut()
            .zip(tokens);
        hand_out(crew, parts, |_, (planes, &token)| {
            let bytes = &stored[token as usize * self.place.stride..][..self.place.stride];
            let mut row = [0f32; MODEL_WIDTH];
            self.decode(bytes, &mut row)?;
            if !row.iter().all(|v| v.is_finite()) {
                return None;
            }
            let (first, others) = planes.split_at_mut(PLANE);
            for (word, value) in first.as_chunks_mut::<4>().0.iter_mut().zip(row) {
                *word = value.to_le_bytes();
            }
            for plane in others.as_chunks_mut::<PLANE>().0.iter_mut() {
                plane.copy_from_slice(first);
            }
            Some(())
        })
        .ok_or_else(|| Stop::NoNumber("a token's embedding".to_owned()))
    }
}

/// 256 values of a Q6_K block: the low four bits of a code lie in two planes of 64 bytes, its high two in two of 32,
/// then sixteen signed multipliers and the block's scale.
fn q6_block(block: &[u8; Q6_BYTES], values: &mut [f32; K_QUANT_ELEMENTS]) {
    let scale = fp16_to_f32(u16::from_le_bytes([block[208], block[209]]));
    for (at, value) in values.iter_mut().enumerate() {
        let (plane, segment, lane) = (at / 128, at % 128 / 32, at % 32);
        let low = (block[plane * 64 + segment % 2 * 32 + lane] >> (4 * (segment / 2))) & 15;
        let high = (block[128 + plane * 32 + lane] >> (2 * segment)) & 3;
        let multiplier = f32::from(block[192 + at / 16] as i8);
        *value = scale * multiplier * (f32::from(low | (high << 4)) - 32.);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_schedule::nemochonk::Alone;

    fn place(code: u32, stride: usize, rows: usize) -> NanoPlace {
        NanoPlace {
            at: 0,
            code,
            width: MODEL_WIDTH,
            rows,
            stride,
        }
    }

    /// Made-up stored rows, the scale of every 210-byte block a finite half.
    fn stored(bytes: usize) -> Vec<u8> {
        let mut state = 0x9e37_79b9_u32;
        let mut row = (0..bytes)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect::<Vec<_>>();
        for block in row.as_chunks_mut::<Q6_BYTES>().0 {
            block[209] &= 0xbf;
        }
        row
    }

    #[test]
    fn a_q6_k_row_has_the_registrys_bits() {
        let row = stored(12 * Q6_BYTES);
        let own = Embedding::new(place(14, 12 * Q6_BYTES, 1)).expect("Q6_K");
        let registry = NumericRegistry::with_standard_formats().expect("the formats");
        let alias = standard_alias(&registry, "gguf-q6-k").expect("an alias");
        let storage =
            RegisteredSemanticRef::of(registry.resolve(&alias).expect("a body")).expect("storage");
        let defined = Embedding {
            place: place(14, 12 * Q6_BYTES, 1),
            rows: Rows::Registry(Box::new((registry, storage))),
        };
        let (mut a, mut b) = ([0f32; MODEL_WIDTH], [0f32; MODEL_WIDTH]);
        own.decode(&row, &mut a).expect("a row");
        defined.decode(&row, &mut b).expect("a row");
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
    }

    #[test]
    fn every_stream_of_a_row_starts_as_its_token_and_a_bad_token_is_refused() {
        let table = [1f32, -2., f32::NAN];
        let bytes = table
            .iter()
            .flat_map(|v| v.to_le_bytes().repeat(MODEL_WIDTH))
            .collect::<Vec<u8>>();
        let own = Embedding::new(place(0, MODEL_WIDTH * 4, 3)).expect("f32");
        let mut streams = vec![0xff; 2 * STREAMS * MODEL_WIDTH * 4];
        own.start_streams(&bytes, &[1, 0], &mut streams, &Alone)
            .expect("two rows");
        let (first, second) = streams.split_at(STREAMS * MODEL_WIDTH * 4);
        assert!(super::super::floats(first).iter().all(|&v| v == -2.));
        assert!(super::super::floats(second).iter().all(|&v| v == 1.));
        for tokens in [[0, 3], [0, 2]] {
            assert!(
                own.start_streams(&bytes, &tokens, &mut streams, &Alone)
                    .is_err()
            );
        }
    }
}
