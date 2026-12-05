// =============================================================================
// File: ctc.rs
// Description: Bounded UTF-8 dictionaries, strict CTC greedy decoding and the binary32 PP-OCR recognizer width (processors.md §6–8).
// Example: let dictionary = Dictionary::ppocrv5()?; let decoder = CtcDecoder::new(&dictionary, 40, 18385, 0.5)?;
// =============================================================================

use crate::refusal::{PortMismatch, TensorProcessorRefusal};

/// The dictionary byte bound, checked before its entries are allocated (§8).
pub const MAX_DICTIONARY_BYTES: usize = 1 << 20;
/// The CTC time-step bound (§8).
pub const MAX_CTC_STEPS: usize = 4096;
/// The CTC class bound, including blank (§8).
pub const MAX_CTC_CLASSES: usize = 65536;

/// UTF-8 dictionary entries in Rust `str::lines()` order, followed by one single-space entry.
/// A general dictionary grants no PP-OCR model identity; the pinned one is [`Self::ppocrv5`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dictionary {
    entries: Vec<String>,
}

impl Dictionary {
    /// Admits already bounded caller-owned bytes before allocating entries. File readers must
    /// apply `MAX_DICTIONARY_BYTES` to their declared length before reading the body (§8).
    ///
    /// # Errors
    /// `DictionaryExtent` above 1 MiB; `DictionaryEncoding` for invalid UTF-8.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, TensorProcessorRefusal> {
        if raw.len() > MAX_DICTIONARY_BYTES {
            return Err(TensorProcessorRefusal::DictionaryExtent);
        }
        let text =
            core::str::from_utf8(raw).map_err(|_| TensorProcessorRefusal::DictionaryEncoding)?;
        let mut entries: Vec<String> = text.lines().map(str::to_owned).collect();
        entries.push(" ".to_owned());
        Ok(Self { entries })
    }

    /// The exact PaddleOCR dictionary from revision a38c087bcb2579f9ccc2068aea02ec893b1c2311,
    /// SHA-256 d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b.
    ///
    /// # Errors
    /// The dictionary admission rules, if the embedded asset is invalid.
    pub fn ppocrv5() -> Result<Self, TensorProcessorRefusal> {
        Self::from_bytes(include_bytes!("../assets/ppocrv5_dict.txt"))
    }

    /// Retained heap bytes: the actual entry-vector capacity and each owned string's capacity.
    /// This differs from the raw-file bound; arithmetic is checked for the caller's accounting.
    #[must_use]
    pub fn heap_bytes(&self) -> Option<usize> {
        self.entries.iter().try_fold(
            self.entries
                .capacity()
                .checked_mul(core::mem::size_of::<String>())?,
            |total, entry| total.checked_add(entry.capacity()),
        )
    }

    /// The entries without blank; class `i ≥ 1` maps to entry `i − 1`.
    #[must_use]
    pub fn entries(&self) -> &[String] {
        &self.entries
    }
}

/// A CTC line: absent text when dropped. A finite emitted score below minimum, or belonging to
/// white-space-only text, is retained; no emission or a non-finite sum has no score (§6).
#[derive(Clone, Debug, PartialEq)]
pub struct CtcLine {
    /// Recognized text, when accepted.
    pub text: Option<String>,
    /// Binary32 mean of the emitted winning values, when finite.
    pub score: Option<f32>,
}

/// Content refusals and systemic resource failures are distinct. A failed allocator is not a
/// `CtcExtent` refusal and must follow the serving entry's ordinary failure/settlement path.
#[derive(Debug)]
pub enum CtcDecodeFailure {
    /// The admitted output bytes differ from the declared port.
    Refused(TensorProcessorRefusal),
    /// Checked memory-demand arithmetic cannot be represented on this host.
    DemandOverflow,
    /// The allocator refused an exact reservation; its original cause is retained.
    Allocation(std::collections::TryReserveError),
}

impl From<TensorProcessorRefusal> for CtcDecodeFailure {
    fn from(refusal: TensorProcessorRefusal) -> Self {
        Self::Refused(refusal)
    }
}

impl core::fmt::Display for CtcDecodeFailure {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Refused(refusal) => core::fmt::Display::fmt(refusal, f),
            Self::DemandOverflow => f.write_str("CTC memory demand overflow"),
            Self::Allocation(cause) => write!(f, "CTC allocation failed: {cause}"),
        }
    }
}

impl std::error::Error for CtcDecodeFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Refused(refusal) => Some(refusal),
            Self::Allocation(cause) => Some(cause),
            Self::DemandOverflow => None,
        }
    }
}

/// Checked CTC memory demand for admission before decoding. Dictionary ownership is retained
/// by the deployment; input, emitted-entry references and text belong to one request. A generic
/// dictionary can yield much more text than its raw file size; S4d must fund this demand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CtcMemoryDemand {
    /// Actual `Vec<String>` and string capacities, excluding the caller-owned original file.
    pub dictionary_heap_bytes: usize,
    /// The exact admitted binary32 input port.
    pub input_bytes: usize,
    /// At most `steps` borrowed entries, reserved once on the first emitted class.
    pub emitted_entries_bytes: usize,
    /// Exact largest UTF-8 text possible under CTC collapse, before score/white-space dropping.
    pub maximum_text_bytes: usize,
}

impl CtcMemoryDemand {
    /// Conservative sum when deployment dictionary and request buffers are alive together.
    /// Serialization and graph-owned memory are separate caller charges.
    #[must_use]
    pub fn peak_bytes(&self) -> Option<usize> {
        self.dictionary_heap_bytes
            .checked_add(self.input_bytes)?
            .checked_add(self.emitted_entries_bytes)?
            .checked_add(self.maximum_text_bytes)
    }
}

/// A dictionary and exact `[1, steps, classes]` geometry admitted before a graph run (§6–8).
#[derive(Clone, Copy, Debug)]
pub struct CtcDecoder<'a> {
    dictionary: &'a Dictionary,
    steps: usize,
    classes: usize,
    minimum: f32,
}

impl<'a> CtcDecoder<'a> {
    /// Checks the dictionary's class count, extents and threshold without allocating.
    ///
    /// # Errors
    /// `CtcClasses`, then `CtcExtent`; `Override` for a non-finite minimum or one outside `[0, 1]`.
    pub fn new(
        dictionary: &'a Dictionary,
        steps: usize,
        classes: usize,
        minimum: f32,
    ) -> Result<Self, TensorProcessorRefusal> {
        if dictionary.entries.len().checked_add(1) != Some(classes) {
            return Err(TensorProcessorRefusal::CtcClasses);
        }
        if steps == 0 || steps > MAX_CTC_STEPS || classes > MAX_CTC_CLASSES {
            return Err(TensorProcessorRefusal::CtcExtent);
        }
        if !(0.0..=1.0).contains(&minimum) {
            return Err(TensorProcessorRefusal::Override);
        }
        Ok(Self {
            dictionary,
            steps,
            classes,
            minimum,
        })
    }

    /// Checked exact maximum text length: alternate the longest and second-longest distinct
    /// classes. With just one dictionary class, blanks separate repeats. The real lengths, not
    /// the dictionary file cap, bound output ownership; no new admission limit is introduced.
    #[must_use]
    pub fn memory_demand(&self) -> Option<CtcMemoryDemand> {
        let mut largest = 0;
        let mut second = 0;
        for entry in &self.dictionary.entries {
            let length = entry.len();
            if length >= largest {
                second = largest;
                largest = length;
            } else if length > second {
                second = length;
            }
        }
        let maximum_text_bytes = self
            .steps
            .div_ceil(2)
            .checked_mul(largest)?
            .checked_add((self.steps / 2).checked_mul(second)?)?;
        Some(CtcMemoryDemand {
            dictionary_heap_bytes: self.dictionary.heap_bytes()?,
            input_bytes: self.steps.checked_mul(self.classes)?.checked_mul(4)?,
            emitted_entries_bytes: self.steps.checked_mul(core::mem::size_of::<&str>())?,
            maximum_text_bytes,
        })
    }

    /// **The oracle of the pick decode** (tests, and the `row-oracle` feature of the dev-dependency): reads exactly the admitted little-endian
    /// binary32 port. First maximum wins, NaN never wins, and blank updates the previous class. Scores accumulate and divide in binary32 (§6).
    /// The served route decodes the device's picks ([`Self::decode_picks`]); this is the definition they equal bit for bit.
    ///
    /// # Errors
    /// `Refused(ProfilePorts)` before allocation when the byte length differs. Checked demand
    /// overflow and allocator failure remain systemic errors, with the allocator's cause.
    #[cfg(any(test, feature = "row-oracle"))]
    pub fn decode(&self, probabilities: &[u8]) -> Result<CtcLine, CtcDecodeFailure> {
        let length = self
            .steps
            .checked_mul(self.classes)
            .and_then(|n| n.checked_mul(4));
        if length != Some(probabilities.len()) {
            return Err(TensorProcessorRefusal::ProfilePorts {
                port: 0,
                mismatch: PortMismatch::Shape,
            }
            .into());
        }
        self.collapse(
            probabilities
                .chunks_exact(self.classes * 4)
                .map(row_best)
                .map(Ok),
        )
    }

    /// Reads a device's picks: `ids` the `int64` index of each step's largest class and `values` that step's value (`f32`), both
    /// little-endian, `steps` of each. A step whose value is not above negative infinity is the blank with value negative infinity, whatever its
    /// id: the device's pick of a row of nothing but NaN is the id `4294967295` with that value, and the row oracle (`row_best`) answers class 0
    /// with it for the same row; both are the blank. The line is the one the row oracle gives for the rows these picks came from, bit for bit.
    ///
    /// # Errors
    /// `Refused(ProfilePorts)` before allocation when a byte length differs; `Refused(CtcClasses)` for an id past the dictionary.
    pub fn decode_picks(&self, ids: &[u8], values: &[u8]) -> Result<CtcLine, CtcDecodeFailure> {
        if self.steps.checked_mul(8) != Some(ids.len())
            || self.steps.checked_mul(4) != Some(values.len())
        {
            return Err(TensorProcessorRefusal::ProfilePorts {
                port: 0,
                mismatch: PortMismatch::Shape,
            }
            .into());
        }
        let picks = ids
            .as_chunks::<8>()
            .0
            .iter()
            .zip(values.as_chunks::<4>().0)
            .map(|(id, value)| {
                let value = f32::from_le_bytes(*value);
                if value > f32::NEG_INFINITY {
                    match usize::try_from(u64::from_le_bytes(*id)) {
                        Ok(class) if class < self.classes => Ok((class, value)),
                        _ => Err(CtcDecodeFailure::Refused(
                            TensorProcessorRefusal::CtcClasses,
                        )),
                    }
                } else {
                    Ok((0, f32::NEG_INFINITY))
                }
            });
        self.collapse(picks)
    }

    /// The CTC collapse over each step's `(class, value)`: blank and repeats dropped, the emitted values averaged (§6).
    fn collapse(
        &self,
        picks: impl Iterator<Item = Result<(usize, f32), CtcDecodeFailure>>,
    ) -> Result<CtcLine, CtcDecodeFailure> {
        self.memory_demand()
            .and_then(|demand| demand.peak_bytes())
            .ok_or(CtcDecodeFailure::DemandOverflow)?;
        let mut emitted: Vec<&str> = Vec::new();
        let mut total = 0.0_f32;
        let mut count = 0_u32;
        let mut previous = None;
        for pick in picks {
            let (best, winning) = pick?;
            if best != 0 && Some(best) != previous {
                let entry = self
                    .dictionary
                    .entries
                    .get(best - 1)
                    .ok_or(TensorProcessorRefusal::CtcClasses)?;
                if emitted.is_empty() {
                    emitted
                        .try_reserve_exact(self.steps)
                        .map_err(CtcDecodeFailure::Allocation)?;
                }
                emitted.push(entry);
                total += winning;
                count += 1;
            }
            previous = Some(best);
        }
        if count == 0 {
            return Ok(CtcLine {
                text: None,
                score: None,
            });
        }
        let score = total / count as f32;
        if !score.is_finite() {
            return Ok(CtcLine {
                text: None,
                score: None,
            });
        }
        let score = if score == 0.0 { 0.0 } else { score };
        if score < self.minimum || emitted.iter().all(|entry| entry.trim().is_empty()) {
            return Ok(CtcLine {
                text: None,
                score: Some(score),
            });
        }
        // Every entry is a slice of the bounded dictionary, and at most 4,096 are emitted.
        // This exact allocation avoids geometric String growth while the references stay live.
        let length = emitted
            .iter()
            .try_fold(0_usize, |length, entry| length.checked_add(entry.len()))
            .ok_or(CtcDecodeFailure::DemandOverflow)?;
        let mut text = String::new();
        text.try_reserve_exact(length)
            .map_err(CtcDecodeFailure::Allocation)?;
        for entry in emitted {
            text.push_str(entry);
        }
        Ok(CtcLine {
            text: Some(text),
            score: Some(score),
        })
    }
}

/// The row oracle's pick: the first class holding a row's largest value, and that value; class 0 and negative infinity when no value is above negative
/// infinity (a row of nothing but `NaN` and negative infinity). A `NaN` never wins. The maximum is folded by eight independent lanes,
/// then the first class equal to it is found, which is the class a left-to-right scan keeping the first strictly larger value ends on.
#[cfg(any(test, feature = "row-oracle"))]
fn row_best(row: &[u8]) -> (usize, f32) {
    let (words, _) = row.as_chunks::<4>();
    let mut lanes = [f32::NEG_INFINITY; 8];
    let (blocks, rest) = words.as_chunks::<8>();
    for block in blocks {
        for (lane, word) in lanes.iter_mut().zip(block) {
            let value = f32::from_le_bytes(*word);
            if value > *lane {
                *lane = value;
            }
        }
    }
    for word in rest {
        let value = f32::from_le_bytes(*word);
        if value > lanes[0] {
            lanes[0] = value;
        }
    }
    let mut largest = f32::NEG_INFINITY;
    for lane in lanes {
        if lane > largest {
            largest = lane;
        }
    }
    if largest == f32::NEG_INFINITY {
        return (0, f32::NEG_INFINITY);
    }
    for (class, word) in words.iter().enumerate() {
        let value = f32::from_le_bytes(*word);
        if value == largest {
            return (class, value);
        }
    }
    (0, f32::NEG_INFINITY)
}

/// The PP-OCR recognition canvas's content width: every arithmetic step is binary32, then
/// round-half-away and clamp to `[1, 320]` (§7). The crop's frame extent is checked first. The OCR route uses
/// [`recognition_width_on`] with its own wider canvas.
///
/// # Errors
/// `FrameExtent` for an invalid crop extent.
pub fn recognition_width(width: u32, height: u32) -> Result<u32, TensorProcessorRefusal> {
    recognition_width_on(width, height, 320)
}

/// [`recognition_width`] on a canvas of `canvas` columns instead of 320.
///
/// # Errors
/// `FrameExtent` for an invalid crop extent.
pub fn recognition_width_on(
    width: u32,
    height: u32,
    canvas: u32,
) -> Result<u32, TensorProcessorRefusal> {
    crate::frame::frame_length(crate::frame::FrameFormat::Rgb8, width, height)?;
    Ok((48.0_f32 * (width as f32 / height as f32))
        .round()
        .clamp(1.0, canvas as f32) as u32)
}

/// **The class of the recognition export this profile serves** (ADR-0070 extended to `onnx-graph`): PP-OCRv5 mobile
/// recognition, `ppocrv5_rec.onnx` (`ilaylow/PP_OCRv5_mobile_onnx@f97b337b`) and any re-training of it.
pub const PPOCR_REC_CLASS: crate::structure::GraphClass = crate::structure::GraphClass {
    family: "ppocr-rec",
    revision: 1,
};

/// **The classes every graph of [`PPOCR_REC_CLASS`] scores**: its head is a MatMul by a `[120, 18385]` weight, which the class's
/// structure digest fixes, so every re-training of the export scores these and a dictionary serves the class only where its
/// entries and the CTC blank are this many ([`RecognizerProfile::with_dictionary`]). The served graph ends in the device pick, whose
/// ports no longer name the count, so this is where it is held.
pub const PPOCR_REC_CLASS_COUNT: usize = 18_385;

/// The structure digest of a recognition export of [`PPOCR_REC_CLASS`] with the device pick appended
/// ([`crate::pick_graph::with_device_pick`]): the file the recognizer profile is loaded as.
pub const PPOCR_REC_PICK_STRUCTURE: [u8; 32] = crate::structure::listed_digest(
    "fe8bdf1db8e22f06fad34c5f0572755b0cc021cab604597ae6c2740151423b77",
);

/// The PP-OCRv5 recognition output profile, the decoder of a graph of [`PPOCR_REC_CLASS`]. Its input preparation and crop run in
/// S8; its dictionary is held to the class's [`PPOCR_REC_CLASS_COUNT`] when it is made, and S4b admits the exact output names
/// and the bounded resolved time extent (§6–7).
#[derive(Clone, Debug)]
pub struct RecognizerProfile {
    dictionary: Dictionary,
}

impl RecognizerProfile {
    /// The recognizer of the embedded PP-OCRv5 dictionary, the one the export was trained with. Another dictionary serves the
    /// class only at the class's length ([`Self::with_dictionary`]).
    ///
    /// # Errors
    /// The pinned dictionary's admission rules.
    pub fn ppocrv5() -> Result<Self, TensorProcessorRefusal> {
        Self::with_dictionary(Dictionary::ppocrv5()?)
    }

    /// **A recognizer of [`PPOCR_REC_CLASS`] decoding by `dictionary`**: the dictionary's entries and the CTC blank must be the
    /// class's [`PPOCR_REC_CLASS_COUNT`], so an id the graph picks always names an entry or the blank.
    ///
    /// # Errors
    /// `CtcClasses` where the dictionary's length is not the class's.
    pub fn with_dictionary(dictionary: Dictionary) -> Result<Self, TensorProcessorRefusal> {
        if dictionary.entries.len().checked_add(1) != Some(PPOCR_REC_CLASS_COUNT) {
            return Err(TensorProcessorRefusal::CtcClasses);
        }
        Ok(Self { dictionary })
    }

    /// `ppocr-rec-v1`, whose decoder stage is `ctc-greedy/v1` (§7).
    #[must_use]
    pub const fn name(&self) -> &'static str {
        "ppocr-rec-v1"
    }

    /// **The oracle's binding** (tests, and the `row-oracle` feature of the dev-dependency): the graph's resolved `[1,T,C]` binary32 output
    /// bound to the pinned dictionary before a run. Threshold admission rounds the decimal override once to binary32 (§4.3). The served
    /// recognizer is bound by its picks ([`Self::bind_picks`]).
    ///
    /// # Errors
    /// `ProfilePorts` for count/name/element/rank/batch mismatch; `CtcClasses`, `CtcExtent` and
    /// `Override` for the decoder's admission rules.
    #[cfg(any(test, feature = "row-oracle"))]
    pub fn bind(
        &self,
        ports: &[crate::profile::GraphPort<'_>],
        minimum: Option<f64>,
    ) -> Result<CtcDecoder<'_>, TensorProcessorRefusal> {
        let &[port] = ports else {
            return Err(TensorProcessorRefusal::ProfilePorts {
                port: 1,
                mismatch: PortMismatch::Count,
            });
        };
        let mismatch = if port.name != "fetch_name_0" {
            Some(PortMismatch::Name)
        } else if port.element != crate::profile::PortElement::F32 {
            Some(PortMismatch::Element)
        } else if !matches!(port.dims, [1, _, _]) {
            Some(PortMismatch::Shape)
        } else {
            None
        };
        if let Some(mismatch) = mismatch {
            return Err(TensorProcessorRefusal::ProfilePorts { port: 0, mismatch });
        }
        let &[_, steps, classes] = port.dims else {
            return Err(TensorProcessorRefusal::ProfilePorts {
                port: 0,
                mismatch: PortMismatch::Shape,
            });
        };
        let steps = usize::try_from(steps).map_err(|_| TensorProcessorRefusal::CtcExtent)?;
        let classes = usize::try_from(classes).map_err(|_| TensorProcessorRefusal::CtcExtent)?;
        let minimum = minimum.unwrap_or(0.5);
        if !(0.0..=1.0).contains(&minimum) {
            return Err(TensorProcessorRefusal::Override);
        }
        CtcDecoder::new(&self.dictionary, steps, classes, minimum as f32)
    }
}

impl RecognizerProfile {
    /// The decoder for a recognizer whose graph ends in the device pick (`ctc_pick_ids` an `int64` `[1, steps, 1]` and `ctc_pick_values` an `f32`
    /// `[1, steps, 1]`, see [`crate::pick_graph::with_device_pick`]); the classes are the dictionary's.
    ///
    /// # Errors
    /// `ProfilePorts` for count/name/element/shape mismatch; `CtcExtent`, `CtcClasses` and `Override` for the decoder's admission rules.
    pub fn bind_picks(
        &self,
        ports: &[crate::profile::GraphPort<'_>],
        minimum: Option<f64>,
    ) -> Result<CtcDecoder<'_>, TensorProcessorRefusal> {
        use crate::profile::PortElement;
        let &[ids, values] = ports else {
            return Err(TensorProcessorRefusal::ProfilePorts {
                port: 1,
                mismatch: PortMismatch::Count,
            });
        };
        for (position, port, name, element) in [
            (0, ids, PICK_IDS_PORT, PortElement::I64),
            (1, values, PICK_VALUES_PORT, PortElement::F32),
        ] {
            let mismatch = if port.name != name {
                Some(PortMismatch::Name)
            } else if port.element != element {
                Some(PortMismatch::Element)
            } else if !matches!(port.dims, [1, _, 1]) {
                Some(PortMismatch::Shape)
            } else {
                None
            };
            if let Some(mismatch) = mismatch {
                return Err(TensorProcessorRefusal::ProfilePorts {
                    port: position,
                    mismatch,
                });
            }
        }
        if ids.dims != values.dims {
            return Err(TensorProcessorRefusal::ProfilePorts {
                port: 1,
                mismatch: PortMismatch::Shape,
            });
        }
        let &[_, steps, _] = ids.dims else {
            return Err(TensorProcessorRefusal::ProfilePorts {
                port: 0,
                mismatch: PortMismatch::Shape,
            });
        };
        let steps = usize::try_from(steps).map_err(|_| TensorProcessorRefusal::CtcExtent)?;
        let minimum = minimum.unwrap_or(0.5);
        if !(0.0..=1.0).contains(&minimum) {
            return Err(TensorProcessorRefusal::Override);
        }
        CtcDecoder::new(
            &self.dictionary,
            steps,
            self.dictionary.entries.len() + 1,
            minimum as f32,
        )
    }
}

/// The output name of the device pick's ids.
pub const PICK_IDS_PORT: &str = "ctc_pick_ids";
/// The output name of the device pick's values.
pub const PICK_VALUES_PORT: &str = "ctc_pick_values";

#[cfg(test)]
mod tests {
    use super::{CtcDecoder, Dictionary, row_best};

    /// The left-to-right scan the decoder used before the lanes: the first strictly larger value wins.
    fn scan(row: &[u8]) -> (usize, f32) {
        let mut best = 0;
        let mut winning = f32::NEG_INFINITY;
        for (class, word) in row.as_chunks::<4>().0.iter().enumerate() {
            let value = f32::from_le_bytes(*word);
            if value > winning {
                best = class;
                winning = value;
            }
        }
        (best, winning)
    }

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// **The lane fold answers the scan's class and value bit for bit**: over random rows of every length from 0 to 40 (the lane
    /// remainder included) with ties, both zeros, infinities and NaNs planted, and over a recognition-sized row.
    ///
    /// **Mutation.** Take the last of equal values, let a NaN win, or drop the remainder: a row below differs.
    #[test]
    fn the_lane_fold_equals_the_left_to_right_scan_bit_for_bit() {
        let specials = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            1.0,
            1.0,
            -1.0,
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut rows = 0;
        for length in 0..=40 {
            for _ in 0..400 {
                let values: Vec<f32> = (0..length)
                    .map(|_| match next() % 5 {
                        0 => specials[(next() % specials.len() as u64) as usize],
                        1 => (next() % 4) as f32,
                        _ => f32::from_bits(next() as u32),
                    })
                    .collect();
                let row = bytes(&values);
                let (class, value) = row_best(&row);
                let (want_class, want_value) = scan(&row);
                assert_eq!(class, want_class, "{values:?}");
                assert_eq!(value.to_bits(), want_value.to_bits(), "{values:?}");
                rows += 1;
            }
        }
        let values: Vec<f32> = (0..18385)
            .map(|_| (next() % 1_000_003) as f32 / 1_000_003.0)
            .collect();
        let row = bytes(&values);
        assert_eq!(row_best(&row).0, scan(&row).0);
        assert!(rows > 16_000);
    }

    /// The pick rule written the slow way (`GreedyPickRepr::of_row`'s): the first index holding the largest number, 4294967295 for a row of nothing but NaN.
    fn picked(row: &[f32]) -> (u64, f32) {
        let largest = row
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .fold(f32::NEG_INFINITY, f32::max);
        match row.iter().position(|v| *v == largest) {
            Some(at) => (at as u64, row[at]),
            None => (u64::from(u32::MAX), f32::NEG_INFINITY),
        }
    }

    /// **A step of nothing but NaN is the blank from its pick and from its row**: the device answers the id 4294967295 with value negative
    /// infinity, the row oracle class 0 with it; the lines are equal and the id is not read as a class.
    ///
    /// **Mutation.** Check the id against the dictionary before the value: the pick of the NaN step is refused as a class past the dictionary.
    #[test]
    fn a_step_of_nothing_but_nan_is_the_blank_from_its_pick_and_from_its_row() {
        let dictionary = Dictionary::from_bytes(b"a\nb\nc\n").unwrap();
        let classes = dictionary.entries().len() + 1;
        let decoder = CtcDecoder::new(&dictionary, 3, classes, 0.0).unwrap();
        let nan = f32::NAN;
        let mut rows = vec![nan; classes];
        rows.extend((0..classes).map(|class| if class == 2 { 0.9 } else { 0.0 }));
        rows.extend(vec![nan; classes]);
        let (mut ids, mut values) = (Vec::new(), Vec::new());
        for row in rows.chunks_exact(classes) {
            let (id, value) = picked(row);
            ids.extend_from_slice(&id.to_le_bytes());
            values.extend_from_slice(&value.to_le_bytes());
        }
        assert_eq!(ids[..8], u64::from(u32::MAX).to_le_bytes());
        assert_eq!(
            f32::from_le_bytes(values[..4].try_into().unwrap()),
            f32::NEG_INFINITY
        );
        let from_rows = decoder.decode(&bytes(&rows)).unwrap();
        let from_picks = decoder.decode_picks(&ids, &values).unwrap();
        assert_eq!(from_rows.text.as_deref(), Some("b"));
        assert_eq!(from_rows.text, from_picks.text);
        assert_eq!(
            from_rows.score.map(f32::to_bits),
            from_picks.score.map(f32::to_bits)
        );
    }

    /// **A line decoded from the device's picks is the line decoded from the rows, bit for bit**: random rows over a small dictionary with NaN,
    /// both infinities, zeros and ties, a row of nothing but NaN and a row of negative infinity among them; text and score equal.
    ///
    /// **Mutation.** Read an id past the dictionary as a class, let a step with value negative infinity emit, or drop the collapse of repeats:
    /// a line below differs.
    #[test]
    fn a_line_from_the_picks_is_the_line_from_the_rows() {
        let dictionary = Dictionary::from_bytes(b"a\nb\nc\nd\ne\nf\ng\n").unwrap();
        let classes = dictionary.entries().len() + 1;
        let decoder = CtcDecoder::new(&dictionary, 24, classes, 0.0).unwrap();
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (mut emitted, mut total) = (0, 0);
        for _ in 0..4000 {
            let mut rows: Vec<f32> = Vec::new();
            for _ in 0..24 {
                let kind = next() % 12;
                for class in 0..classes {
                    rows.push(match kind {
                        0 => f32::NAN,
                        1 => f32::NEG_INFINITY,
                        2 => 0.0,
                        3 => {
                            if next() % 3 == 0 {
                                f32::NAN
                            } else {
                                f32::NEG_INFINITY
                            }
                        }
                        _ => {
                            // a peaked step: one class high, a tie sometimes
                            let peak = (next() % classes as u64) as usize;
                            if class == peak || (kind == 4 && class == (peak + 2) % classes) {
                                0.5 + (peak as f32) / 100.0
                            } else {
                                (next() >> 40) as f32 / (1_u64 << 24) as f32 * 0.01
                            }
                        }
                    });
                }
            }
            let probabilities = bytes(&rows);
            let (mut ids, mut values) = (Vec::new(), Vec::new());
            for row in rows.chunks_exact(classes) {
                let (id, value) = picked(row);
                ids.extend_from_slice(&id.to_le_bytes());
                values.extend_from_slice(&value.to_le_bytes());
            }
            let from_rows = decoder.decode(&probabilities).unwrap();
            let from_picks = decoder.decode_picks(&ids, &values).unwrap();
            assert_eq!(from_rows.text, from_picks.text);
            assert_eq!(
                from_rows.score.map(f32::to_bits),
                from_picks.score.map(f32::to_bits)
            );
            total += 1;
            emitted += usize::from(from_rows.text.is_some());
        }
        assert!(
            emitted > 100 && total == 4000,
            "{emitted} of {total} lines had text"
        );
        // lengths and ids past the dictionary are refused before anything is read
        assert!(decoder.decode_picks(&[0; 8], &[0; 4]).is_err());
        let ids: Vec<u8> = (0..24).flat_map(|_| 99_u64.to_le_bytes()).collect();
        let values: Vec<u8> = (0..24).flat_map(|_| 0.9_f32.to_le_bytes()).collect();
        assert!(decoder.decode_picks(&ids, &values).is_err());
    }
}
