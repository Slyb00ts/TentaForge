// =============================================================================
// File: nano/embed.rs
// Description: The rows a NemoChonk Nano pass starts from, laid into the three residual streams on the host: a token's
//              embedding, decoded from its own stored bytes in the sealed arena, or an image row of the paired tower.
// Example: embedding.start_streams(arena.as_bytes(), starts, 0..tokens.len(), streams, &crew)?;
// =============================================================================

use std::ops::Range;
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, NumericRegistry,
    RegisteredSemanticRef, ScalarByteOrder, decode_block, fp16_to_f32, standard_alias,
};

use tenta_schedule::nemochonk::{Crew, hand_out};

use crate::nano_price::{MODEL_WIDTH, STREAMS};
use crate::platform::ImageCall;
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

/// **What the rows of a step start from**: its tokens, and the image rows that stand in for some of them.
#[derive(Clone, Copy)]
pub(crate) struct Starts<'t> {
    pub(crate) tokens: &'t [u32],
    pub(crate) images: Option<&'t ImageCall<'t>>,
}

impl<'t> Starts<'t> {
    /// Whether the image rows are as many as the plan of the call takes, each as wide as the model.
    pub(super) fn whole(&self) -> bool {
        self.images
            .is_none_or(|own| own.rows.len() == own.plan.rows() * MODEL_WIDTH * 2)
    }

    /// Whether an image row stands in for token `at`.
    pub(super) fn is_image(&self, at: usize) -> bool {
        self.image(at).is_some()
    }

    /// The image row in FP16 that stands in for token `at`, or none for a token of its own.
    fn image(&self, at: usize) -> Option<&'t [u8]> {
        let own = self.images?;
        let segments = &own.plan.segments;
        let segment = segments.partition_point(|segment| segment.offset <= at);
        let segment = segments.get(segment.checked_sub(1)?)?;
        let within = at - segment.offset;
        if within >= segment.count {
            return None;
        }
        // the rows handed over begin at the call's first
        let row = segment.row - segments[0].row + within;
        own.rows
            .get(row * MODEL_WIDTH * 2..)?
            .get(..MODEL_WIDTH * 2)
    }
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
    pub(super) fn new(place: NanoPlace, name: &str) -> AppleResult<Self> {
        let refused = |reason: String| {
            AppleRefusal::NotComputed(format!("NemoChonk Nano on the Apple GPU: {name}: {reason}"))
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

    pub(super) const fn place(&self) -> NanoPlace {
        self.place
    }

    /// The embedding of `token` over the sealed `arena`, or `None` for one it does not hold.
    pub(super) fn row(&self, arena: &[u8], token: u32) -> Option<[f32; MODEL_WIDTH]> {
        let NanoPlace { at, stride, .. } = self.place;
        let mut out = [0.; MODEL_WIDTH];
        let row = arena.get(at + token as usize * stride..)?.get(..stride)?;
        self.decode(row, &mut out)?;
        Some(out)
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

    /// **Starts the streams of a pass** over the tokens `span` of a step: a row of all three is its token's embedding, or
    /// the image row that stands in for it.
    ///
    /// # Errors
    ///
    /// A token past the vocabulary or a slot shorter than the rows, refused; a stored row or an image row that is not
    /// finite, which has no number to start from. Nothing of the seat is touched.
    pub(super) fn start_streams(
        &self,
        arena: &[u8],
        starts: Starts<'_>,
        span: Range<usize>,
        streams: &mut [u8],
        crew: &impl Crew,
    ) -> Result<(), Stop> {
        const PLANE: usize = MODEL_WIDTH * 4;
        let stored = arena
            .get(self.place.at..self.place.at + self.place.bytes())
            .ok_or(Stop::Refused(AppleRefusal::OutOfRange))?;
        let from = span.start;
        let tokens = starts
            .tokens
            .get(span)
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
        hand_out(crew, parts, |at, (planes, &token)| {
            let mut row = [0f32; MODEL_WIDTH];
            if let Some(image) = starts.image(from + at) {
                for (value, &bytes) in row.iter_mut().zip(image.as_chunks::<2>().0) {
                    *value = fp16_to_f32(u16::from_le_bytes(bytes));
                }
            } else {
                let bytes = &stored[token as usize * self.place.stride..][..self.place.stride];
                self.decode(bytes, &mut row)?;
            }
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
        .ok_or_else(|| Stop::NoNumber("a token's embedding or an image row".to_owned()))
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
        let own = Embedding::new(place(14, 12 * Q6_BYTES, 1), "token_embd.weight").expect("Q6_K");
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
        let own = Embedding::new(place(0, MODEL_WIDTH * 4, 3), "token_embd.weight").expect("f32");
        let mut streams = vec![0xff; 2 * STREAMS * MODEL_WIDTH * 4];
        let of = |tokens: &'static [u32]| Starts {
            tokens,
            images: None,
        };
        own.start_streams(&bytes, of(&[1, 0]), 0..2, &mut streams, &Alone)
            .expect("two rows");
        let (first, second) = streams.split_at(STREAMS * MODEL_WIDTH * 4);
        assert!(super::super::floats(first).iter().all(|&v| v == -2.));
        assert!(super::super::floats(second).iter().all(|&v| v == 1.));
        for tokens in [&[0, 3], &[0, 2]] {
            assert!(
                own.start_streams(&bytes, of(tokens), 0..2, &mut streams, &Alone)
                    .is_err()
            );
        }
    }

    /// Two images in one call, the first begun in the call before: a pass cut anywhere starts each pad from its own row
    /// of the tower and every other token from its embedding.
    #[test]
    fn a_pad_starts_as_its_image_row_wherever_the_pass_is_cut() {
        use tenta_schedule::image_rows::{ImageCursor, WindowGrid, plan_call};
        const PAD: u32 = 2;
        let table = [1f32, -2., f32::NAN];
        let bytes = table
            .iter()
            .flat_map(|v| v.to_le_bytes().repeat(MODEL_WIDTH))
            .collect::<Vec<u8>>();
        let own = Embedding::new(place(0, MODEL_WIDTH * 4, 3), "token_embd.weight").expect("f32");
        let tokens = [PAD, PAD, 0, 1, PAD, PAD, PAD, 0];
        let held = ImageCursor {
            consumed: 1,
            after_pad: true,
        };
        let windows = [WindowGrid { nx: 3, ny: 1 }; 2];
        let plan = plan_call(&tokens, PAD, 5, held, &windows).expect("two runs");
        let rows = (1..6)
            .flat_map(|row| {
                tenta_quant::f32_to_fp16(10. * row as f32)
                    .to_le_bytes()
                    .repeat(MODEL_WIDTH)
            })
            .collect::<Vec<u8>>();
        let call = ImageCall {
            plan: &plan,
            rows: &rows,
        };
        let starts = Starts {
            tokens: &tokens,
            images: Some(&call),
        };
        assert!(starts.whole());
        let wanted = [10., 20., 1., -2., 30., 40., 50., 1.];
        for cut in 0..=tokens.len() {
            for span in [0..cut, cut..tokens.len()] {
                let mut streams = vec![0xff; span.len() * STREAMS * MODEL_WIDTH * 4];
                own.start_streams(&bytes, starts, span.clone(), &mut streams, &Alone)
                    .expect("rows");
                let streams = super::super::floats(&streams);
                for (row, &wanted) in streams
                    .chunks(STREAMS * MODEL_WIDTH)
                    .zip(&wanted[span.clone()])
                {
                    assert!(row.iter().all(|&value| value == wanted), "{span:?}");
                }
            }
        }
        let short = ImageCall {
            plan: &plan,
            rows: &rows[2..],
        };
        assert!(
            !Starts {
                images: Some(&short),
                ..starts
            }
            .whole()
        );
    }
}
