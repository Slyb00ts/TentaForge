// =============================================================================
// File: image_input.rs
// Description: Reads the image parts of a chat message (ADR-0065 §6.1): a base64 `data:` URL of a PNG or JPEG, never a remote address, and cuts each into the patch rows the loaded vision tower reads.
// Example: let image = reader.prepare(&bytes)?; let tokens = expand_image_pads(&tokens, pad, closing, &[image.rows])?;
// =============================================================================

use tenta_tensor_processors::longest_edge_patches::{
    LongestEdgeSpec, longest_edge_patches, longest_edge_size,
};
use tenta_tensor_processors::vision_patches::{
    ImagePatches, QWEN3_VL_SPEC, VisionPatchRefusal, patch_values, qwen_vl_patches, smart_resize,
};
use tenta_tensor_processors::{IMAGE_LIMITS, ImageHeader, decode_rgb};

use crate::error::{ServingRefusal, ServingResult};
use crate::vision_artifact::VisionArtifact;

/// The most images one request may carry.
pub const MAX_IMAGES_PER_REQUEST: usize = 16;

/// The most bytes of one encoded image, the `image-decode` v1 file bound (32 MiB).
pub const MAX_IMAGE_FILE_BYTES: usize = 32 * 1024 * 1024;

const FIELD: &str = "content[].image_url.url";

fn not_a_data_url() -> ServingRefusal {
    ServingRefusal::RequestFieldWrongType {
        field: FIELD,
        expected: "a base64 data: URL of a PNG or JPEG image",
    }
}

/// The bytes of an image a request named by `url`.
///
/// Only `data:image/png;base64,…` and `data:image/jpeg;base64,…` are read. A remote address
/// (`http`, `https`, `file`, anything else) is refused by name and never fetched: a server that
/// fetches what a client names is a request forgery channel into the network it runs in.
pub fn bytes_of_image_url(url: &str) -> ServingResult<Vec<u8>> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(ServingRefusal::RequestFieldNotImplemented {
            field: "content[].image_url.url (a remote address is never fetched; send a data: URL)"
                .to_owned(),
        });
    };
    let Some((header, payload)) = rest.split_once(',') else {
        return Err(not_a_data_url());
    };
    let mut parameters = header.split(';');
    let media = parameters.next().unwrap_or_default();
    if !media.eq_ignore_ascii_case("image/png") && !media.eq_ignore_ascii_case("image/jpeg") {
        return Err(not_a_data_url());
    }
    if parameters.next_back() != Some("base64") {
        return Err(not_a_data_url());
    }
    if payload.len() / 4 * 3 > MAX_IMAGE_FILE_BYTES {
        return Err(ServingRefusal::RequestFieldOutOfRange {
            field: FIELD,
            value: (payload.len() / 4 * 3) as f64,
            lowest: 1.0,
            highest: MAX_IMAGE_FILE_BYTES as f64,
        });
    }
    let bytes = base64_decode(payload).ok_or_else(not_a_data_url)?;
    if bytes.is_empty() {
        return Err(not_a_data_url());
    }
    Ok(bytes)
}

/// Standard base64 with padding, nothing else: no whitespace, no URL alphabet, no stray bits.
pub(crate) fn base64_decode(text: &str) -> Option<Vec<u8>> {
    fn sextet(byte: u8) -> Option<u32> {
        match byte {
            b'A'..=b'Z' => Some(u32::from(byte - b'A')),
            b'a'..=b'z' => Some(u32::from(byte - b'a') + 26),
            b'0'..=b'9' => Some(u32::from(byte - b'0') + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let raw = text.as_bytes();
    if raw.len() & 3 != 0 {
        return None;
    }
    let groups = raw.len() / 4;
    let mut out = Vec::with_capacity(groups * 3);
    for index in 0..groups {
        let group = raw.get(index * 4..index * 4 + 4)?;
        let last = index + 1 == groups;
        let pad = if last {
            group.iter().rev().take_while(|byte| **byte == b'=').count()
        } else {
            0
        };
        if pad > 2 {
            return None;
        }
        let mut word = 0_u32;
        for (position, byte) in group.iter().enumerate() {
            let value = if position >= 4 - pad {
                0
            } else {
                sextet(*byte)?
            };
            word = (word << 6) | value;
        }
        // The bits a padded group leaves unused must be zero, so one image has one spelling.
        if (pad == 1 && word & 0xff != 0) || (pad == 2 && word & 0xffff != 0) {
            return None;
        }
        let bytes = word.to_be_bytes();
        out.extend_from_slice(bytes.get(1..4 - pad)?);
    }
    Some(out)
}

/// One image of a request after the host's own work: its patch rows and the number of embedding
/// rows the vision tower answers for it, which is the number of pads its place in the prompt holds.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedImage {
    /// The grid's width and height in patches before the 2x2 merge.
    pub grid_w: u32,
    pub grid_h: u32,
    /// `grid_w * grid_h` rows of the tower's input width.
    pub patches: Vec<f32>,
    /// The rows the tower answers, one placeholder each: the merged ones, and for a tower that
    /// writes a break behind every merged row but the last, those too.
    pub rows: usize,
}

fn refused(refusal: VisionPatchRefusal) -> ServingRefusal {
    ServingRefusal::RequestFieldWrongType {
        field: FIELD,
        expected: match refusal {
            VisionPatchRefusal::FrameTooLarge => "an image within the tower's patch budget",
            _ => "an image the vision preprocessing admits",
        },
    }
}

/// **How the images of a served model are read** (ADR-0065 §4): the processor its vision tower was
/// trained behind and the marks its template and vocabulary spell an image with. The tower's artifact
/// names it, and the runtime carries it from where the tower is attached.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ImageReader {
    /// `qwen3vl-vision-tower`: `qwen-vl-patches` v1. The template closes an image itself.
    #[default]
    QwenVl,
    /// `nemochonk-vision-tower`: `longest-edge-patches` v1. The template writes one `[IMG]` an image;
    /// its rows, breaks among them, are read at as many, and `[IMG_END]` closes them.
    LongestEdge(LongestEdgeSpec),
}

impl ImageReader {
    /// The reader of the images of the tower `artifact` holds.
    ///
    /// # Errors
    ///
    /// Never for an artifact `vision_artifact` built.
    pub fn of_tower(artifact: &VisionArtifact) -> ServingResult<Self> {
        if artifact.profile() == crate::vision_artifact::VISION_PROFILE {
            return Ok(Self::QwenVl);
        }
        let vision = artifact.vision()?;
        Ok(Self::LongestEdge(LongestEdgeSpec {
            patch: vision.patch_size,
            merge: vision.spatial_merge,
            longest_edge: vision.patch_size * vision.position_side,
            mean: vision.image_mean_bits.map(f32::from_bits),
            std: vision.image_std_bits.map(f32::from_bits),
        }))
    }

    /// The spelling of the token whose places in a prompt the tower's rows are read at.
    #[must_use]
    pub const fn pad(&self) -> &'static str {
        match self {
            Self::QwenVl => "<|image_pad|>",
            Self::LongestEdge(_) => "[IMG]",
        }
    }

    /// The spelling of the token the host writes behind an image's last pad, where the template
    /// writes none.
    #[must_use]
    pub const fn closing(&self) -> Option<&'static str> {
        match self {
            Self::QwenVl => None,
            Self::LongestEdge(_) => Some("[IMG_END]"),
        }
    }

    /// The bytes of the patch rows [`Self::prepare`] cuts an encoded image into, by its header alone.
    ///
    /// # Errors
    ///
    /// Bytes whose header is no image's within the decoder's bounds, or a frame the processor refuses.
    pub(crate) fn patch_bytes(&self, bytes: &[u8]) -> ServingResult<u64> {
        let header = ImageHeader::read(bytes, &IMAGE_LIMITS).map_err(ServingRefusal::Image)?;
        let (mut width, mut height) = header.stored();
        if header.orientation().transposes() {
            (width, height) = (height, width);
        }
        let values = match self {
            Self::QwenVl => smart_resize(width, height, &QWEN3_VL_SPEC).map(|(across, down)| {
                let patches =
                    u64::from(across / QWEN3_VL_SPEC.patch) * u64::from(down / QWEN3_VL_SPEC.patch);
                patches * patch_values(&QWEN3_VL_SPEC) as u64
            }),
            Self::LongestEdge(spec) => longest_edge_size(width, height, spec)
                .map(|(across, down)| u64::from(across) * u64::from(down) * 3),
        };
        values.map(|values| values * 4).map_err(refused)
    }

    /// Decodes an encoded image (`image-decode` v1) and cuts it into the tower's patch rows.
    ///
    /// # Errors
    ///
    /// Bytes that are no image within the decoder's bounds, or a frame the processor refuses.
    pub fn prepare(&self, bytes: &[u8]) -> ServingResult<PreparedImage> {
        let header = ImageHeader::read(bytes, &IMAGE_LIMITS).map_err(ServingRefusal::Image)?;
        let image = decode_rgb(bytes, &header).map_err(ServingRefusal::Image)?;
        let (cut, rows) = match self {
            Self::QwenVl => {
                let cut = qwen_vl_patches(&image.rgb, image.width, image.height, &QWEN3_VL_SPEC)
                    .map_err(refused)?;
                let rows = cut.merged_tokens(&QWEN3_VL_SPEC) as usize;
                (cut, rows)
            }
            Self::LongestEdge(spec) => {
                let cut = longest_edge_patches(&image.rgb, image.width, image.height, spec)
                    .map_err(refused)?;
                let [across, down] =
                    [cut.grid_w, cut.grid_h].map(|side| (side / spec.merge) as usize);
                (cut, across * down + down - 1)
            }
        };
        let ImagePatches {
            grid_w,
            grid_h,
            patches,
            ..
        } = cut;
        Ok(PreparedImage {
            grid_w,
            grid_h,
            patches,
            rows,
        })
    }
}

/// Replaces the single pad the template wrote for each image by as many pads as the image has
/// rows, and `closing` behind them where the host closes an image. `pad` is the model's placeholder id; there must be exactly one in `tokens` for every
/// image, because the template wrote exactly one and a client's text cannot spell the id. A
/// prompt that ends on a placeholder nothing closes is refused (a pad alone in its last chunk).
pub fn expand_image_pads(
    tokens: &[u32],
    pad: u32,
    closing: Option<u32>,
    rows: &[usize],
) -> ServingResult<Vec<u32>> {
    let found = tokens.iter().filter(|token| **token == pad).count();
    if found != rows.len() {
        return Err(ServingRefusal::ChatTemplateLacks {
            field: "image_url".to_owned(),
            reason: format!(
                "the rendered prompt holds {found} image placeholders for {} images",
                rows.len()
            ),
        });
    }
    // **A prompt that ends on a placeholder is refused** (TF-P02-136): a backend runs a one-token
    // prompt chunk as a step and takes no image rows there, and cut from zero on the pinned grid
    // the only chunk of one token a prompt can have is its last. A template that writes its
    // `<|vision_end|>` after the pads (every Qwen-VL template) never ends on one.
    if found > 0 && closing.is_none() && tokens.last() == Some(&pad) {
        return Err(ServingRefusal::ChatTemplateLacks {
            field: "image_url".to_owned(),
            reason: "the rendered prompt ends on an image placeholder; the template must close \
                     the image before the prompt ends"
                .to_owned(),
        });
    }
    let total = rows.iter().fold(0_usize, |sum, count| {
        sum.saturating_add(*count + usize::from(closing.is_some()))
    });
    let mut out = Vec::with_capacity(tokens.len().saturating_add(total).saturating_sub(found));
    let mut next = rows.iter();
    for token in tokens {
        if *token == pad {
            let count = next.next().copied().unwrap_or(1);
            out.extend(std::iter::repeat_n(pad, count));
            out.extend(closing);
        } else {
            out.push(*token);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_the_rfc_4648_vectors() {
        for (plain, coded) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64_decode(coded).as_deref(), Some(plain.as_bytes()));
        }
    }

    #[test]
    fn base64_refuses_what_is_not_the_canonical_spelling() {
        for bad in [
            "Zg=", "Zg", "Zh==", "Zm9=", "Zm9v\n", "Zm 9v", "Z===", "Zm9v====", "=m9v", "Zg-_",
        ] {
            assert_eq!(base64_decode(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn a_png_data_url_is_read() {
        let bytes = bytes_of_image_url("data:image/png;base64,Zm9vYmFy").expect("a data URL");
        assert_eq!(bytes, b"foobar");
        assert!(bytes_of_image_url("data:image/jpeg;charset=x;base64,Zm9v").is_ok());
    }

    #[test]
    fn a_remote_address_is_refused_and_never_fetched() {
        for url in [
            "http://example.com/a.png",
            "https://example.com/a.png",
            "file:///etc/passwd",
            "ftp://x/y",
        ] {
            assert!(matches!(
                bytes_of_image_url(url),
                Err(ServingRefusal::RequestFieldNotImplemented { .. })
            ));
        }
    }

    #[test]
    fn other_data_urls_are_refused() {
        for url in [
            "data:text/plain;base64,Zm9v",
            "data:image/gif;base64,Zm9v",
            "data:image/png,Zm9v",
            "data:image/png;base64",
            "data:image/png;base64,",
            "data:image/png;base64,Zm9",
        ] {
            assert!(
                matches!(
                    bytes_of_image_url(url),
                    Err(ServingRefusal::RequestFieldWrongType { .. })
                ),
                "{url}"
            );
        }
    }

    #[test]
    fn each_pad_becomes_as_many_as_its_image_has_rows() {
        assert_eq!(
            expand_image_pads(&[1, 9, 2, 9, 3], 9, None, &[3, 2]).expect("two images"),
            vec![1, 9, 9, 9, 2, 9, 9, 3]
        );
        assert_eq!(
            expand_image_pads(&[1, 2], 9, None, &[]).expect("none"),
            vec![1, 2]
        );
    }

    /// **An image the host closes** (`[IMG_END]`): its closing token stands behind its own last pad, before whatever
    /// the template wrote next, the next image's pads or nothing at all.
    #[test]
    fn the_host_closes_each_image_where_the_template_does_not() {
        assert_eq!(
            expand_image_pads(&[1, 9, 2, 9, 9, 3], 9, Some(7), &[3, 2, 1]).expect("three images"),
            vec![1, 9, 9, 9, 7, 2, 9, 9, 7, 9, 7, 3]
        );
        assert_eq!(
            expand_image_pads(&[1, 9], 9, Some(7), &[2]).expect("closed by the host"),
            vec![1, 9, 9, 7]
        );
    }

    /// **A Nano tower's rows are its merged ones and a break behind each merged row but the last**, and its frame is the
    /// client's own, never enlarged: a 120 x 104 picture is five merged cells by four.
    #[test]
    fn a_nano_image_counts_its_break_rows() {
        let reader = ImageReader::LongestEdge(LongestEdgeSpec {
            patch: 14,
            merge: 2,
            longest_edge: 1540,
            mean: [0.5; 3],
            std: [0.5; 3],
        });
        // read, not included: this crate compiles nothing from outside its own `src`
        let png = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tensor-processors/tests/fixtures/images/crop.png"
        ))
        .unwrap();
        let image = reader.prepare(&png).expect("prepared");
        assert_eq!((image.grid_w, image.grid_h), (10, 8));
        assert_eq!(image.rows, 5 * 4 + 3);
        assert_eq!(image.patches.len(), 10 * 8 * 588);
    }

    #[test]
    fn a_pad_count_that_differs_from_the_image_count_is_refused() {
        assert!(expand_image_pads(&[1, 9, 2], 9, None, &[1, 1]).is_err());
        assert!(expand_image_pads(&[1, 9, 9, 2], 9, None, &[1]).is_err());
    }

    /// **A prompt that ends on an image placeholder is refused** (TF-P02-136): its last chunk
    /// could be the pad alone, which a backend runs as a step without image rows; the same prompt
    /// closed by any token after the pad expands, and a prompt with no image is never asked.
    #[test]
    fn a_prompt_that_ends_on_a_placeholder_is_refused() {
        assert!(matches!(
            expand_image_pads(&[1, 9], 9, None, &[4]),
            Err(ServingRefusal::ChatTemplateLacks { .. })
        ));
        assert_eq!(
            expand_image_pads(&[1, 9, 3], 9, None, &[2]).expect("closed"),
            vec![1, 9, 9, 3]
        );
        assert_eq!(
            expand_image_pads(&[1, 9], 8, None, &[]).expect("no image"),
            vec![1, 9]
        );
    }
}
