// =============================================================================
// File: longest_edge_patches.rs
// Description: `longest-edge-patches` v1 (ADR-0016 amendment of 2026-12-23): an upright `rgb8` frame to the patch rows NemoChonk Nano's vision tower reads, bit for bit llama.cpp's mtmd preprocessing at 8f3abefc for a `bicubic_opencv` projector: the longest edge held to the model's, each side rounded up to whole merged cells, OpenCV's bicubic from the original pixels, the model's mean and deviation, patches in raster order.
// Example: let patches = longest_edge_patches(&rgb, 1280, 720, &spec)?;
// =============================================================================

use crate::vision_patches::{ImagePatches, MAX_FRAME_PIXELS, VisionPatchRefusal};

/// What the processor is built from, read from the projector's `clip.vision.*` keys.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LongestEdgeSpec {
    /// `patch_size`.
    pub patch: u32,
    /// `spatial_merge_size`: a merged cell covers `merge x merge` patches.
    pub merge: u32,
    /// `preproc_image_size`: a frame whose longer side is past it is scaled down to it. A multiple of
    /// `patch * merge`, so no rounding up passes it.
    pub longest_edge: u32,
    /// `image_mean` and `image_std`, a channel.
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// The size a frame is resized to, `(width, height)`: scaled by `longest_edge / longer side` where
/// that shrinks it (each side rounded half to even, at least one), then each side up to a multiple of
/// `patch * merge`. The aspect ratio is not kept past that rounding, and nothing is padded.
///
/// # Errors
/// [`VisionPatchRefusal::BadSpec`] for a spec without a side or a longest edge off the cell grid, and
/// [`VisionPatchRefusal::BadFrame`] for a frame without a side.
pub fn longest_edge_size(
    width: u32,
    height: u32,
    spec: &LongestEdgeSpec,
) -> Result<(u32, u32), VisionPatchRefusal> {
    let cell = spec
        .patch
        .checked_mul(spec.merge)
        .filter(|cell| {
            *cell > 0 && spec.longest_edge > 0 && spec.longest_edge.is_multiple_of(*cell)
        })
        .ok_or(VisionPatchRefusal::BadSpec)?;
    if width == 0 || height == 0 {
        return Err(VisionPatchRefusal::BadFrame);
    }
    let ratio = f64::from(width.max(height)) / f64::from(spec.longest_edge);
    let side = |edge: u32| {
        let held = if ratio > 1.0 {
            ((f64::from(edge) / ratio).round_ties_even() as u32).max(1)
        } else {
            edge
        };
        held.div_ceil(cell) * cell
    };
    Ok((side(width), side(height)))
}

/// One output index's four taps: the source indices, held to the edge, and their weights.
#[derive(Clone, Copy)]
struct Taps {
    at: [usize; 4],
    weight: [f32; 4],
}

/// OpenCV's `INTER_CUBIC` taps along one axis, `a = -0.75`, no antialiasing on the way down.
fn taps(from: usize, to: usize) -> Vec<Taps> {
    const A: f32 = -0.75;
    let scale = from as f64 / to as f64;
    (0..to)
        .map(|index| {
            let position = ((index as f64 + 0.5) * scale - 0.5) as f32;
            let base = position.floor();
            let x = position - base;
            let y = 1.0 - x;
            let first = A * x * y * y;
            let second = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
            let third = ((A + 2.0) * y - (A + 3.0)) * y * y + 1.0;
            Taps {
                at: std::array::from_fn(|tap| {
                    (base as i64 + tap as i64 - 1).clamp(0, from as i64 - 1) as usize
                }),
                weight: [first, second, third, 1.0 - first - second - third],
            }
        })
        .collect()
}

/// One resized row's `rgb` values, unnormalised (0 to 255, past them where the cubic overshoots).
fn resized_row(rgb: &[u8], stride: usize, row: &Taps, columns: &[Taps], out: &mut [[f32; 3]]) {
    let lines: [&[[u8; 3]]; 4] = row.at.map(|line| {
        rgb.get(line * stride..(line + 1) * stride)
            .map_or(&[][..], |line| line.as_chunks::<3>().0)
    });
    for (column, out) in columns.iter().zip(out) {
        let mut sum = [0.0_f32; 3];
        for (line, down) in lines.iter().zip(row.weight) {
            for (at, across) in column.at.iter().zip(column.weight) {
                let weight = across * down;
                if let Some(pixel) = line.get(*at) {
                    for (sum, value) in sum.iter_mut().zip(pixel) {
                        *sum += f32::from(*value) * weight;
                    }
                }
            }
        }
        *out = sum;
    }
}

/// An upright `rgb8` frame to the tower's patches.
///
/// 1. [`longest_edge_size`] picks the target sides.
/// 2. The frame is resized to them from its original pixels, in binary32 and unclipped, unless it has
///    them.
/// 3. Each value is `(v / 255 - mean) / std` of its channel.
/// 4. Patches are cut `patch x patch`, channel first, and ordered row by row over the image.
///
/// A band of patch rows reads the frame and writes its own patches, so bands run on several threads
/// and the values are the same on any count.
///
/// # Errors
/// [`VisionPatchRefusal`] for a bad spec or frame; an allocation that fails is
/// [`VisionPatchRefusal::FrameTooLarge`].
pub fn longest_edge_patches(
    rgb: &[u8],
    width: u32,
    height: u32,
    spec: &LongestEdgeSpec,
) -> Result<ImagePatches, VisionPatchRefusal> {
    let (target_w, target_h) = longest_edge_size(width, height, spec)?;
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_FRAME_PIXELS {
        return Err(VisionPatchRefusal::FrameTooLarge);
    }
    if rgb.len() as u64 != pixels * 3 {
        return Err(VisionPatchRefusal::BadFrame);
    }
    let patch = spec.patch as usize;
    let (dst_w, dst_h) = (target_w as usize, target_h as usize);
    let (grid_w, grid_h) = (dst_w / patch, dst_h / patch);
    let band = dst_w * patch * 3;
    let mut patches = Vec::new();
    patches
        .try_reserve_exact(band * grid_h)
        .map_err(|_| VisionPatchRefusal::FrameTooLarge)?;
    patches.resize(band * grid_h, 0.0_f32);
    let same = (target_w, target_h) == (width, height);
    let (columns, rows) = if same {
        (Vec::new(), Vec::new())
    } else {
        (taps(width as usize, dst_w), taps(height as usize, dst_h))
    };
    let stride = width as usize * 3;
    let cut = |index: usize, out: &mut [f32]| {
        let mut line = vec![[0.0_f32; 3]; dst_w];
        for y in 0..patch {
            let at = index * patch + y;
            if let Some(row) = rows.get(at) {
                resized_row(rgb, stride, row, &columns, &mut line);
            } else if let Some(row) = rgb.get(at * stride..(at + 1) * stride) {
                for (out, pixel) in line.iter_mut().zip(row.as_chunks::<3>().0) {
                    *out = pixel.map(f32::from);
                }
            }
            for (cells, out) in line
                .chunks_exact(patch)
                .zip(out.chunks_exact_mut(patch * patch * 3))
            {
                let norms = spec.mean.iter().zip(&spec.std);
                for (channel, (plane, (mean, std))) in
                    out.chunks_exact_mut(patch * patch).zip(norms).enumerate()
                {
                    let values = cells.iter().filter_map(|pixel| pixel.get(channel));
                    for (out, value) in plane.iter_mut().skip(y * patch).zip(values) {
                        *out = (value / 255.0 - mean) / std;
                    }
                }
            }
        }
    };
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(8)
        .min(grid_h.div_ceil(8));
    let share = grid_h.div_ceil(threads);
    std::thread::scope(|scope| {
        for (part, bands) in patches.chunks_mut(band * share).enumerate() {
            let cut = &cut;
            let mut run = move || {
                for (index, out) in bands.chunks_exact_mut(band).enumerate() {
                    cut(part * share + index, out);
                }
            };
            if threads == 1 {
                run();
            } else {
                scope.spawn(run);
            }
        }
    });
    Ok(ImagePatches {
        grid_w: u32::try_from(grid_w).map_err(|_| VisionPatchRefusal::FrameTooLarge)?,
        grid_h: u32::try_from(grid_h).map_err(|_| VisionPatchRefusal::FrameTooLarge)?,
        patches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The settings of the Preview's mmproj.
    const NANO: LongestEdgeSpec = LongestEdgeSpec {
        patch: 14,
        merge: 2,
        longest_edge: 1540,
        mean: [0.481_454_67, 0.457_827_5, 0.408_210_72],
        std: [0.268_629_55, 0.261_302_6, 0.275_777_1],
    };

    /// The synthetic frame of `evidence/TF-P02-142/image_processor_control.cpp`.
    fn pattern(width: u32, height: u32) -> Vec<u8> {
        (0..u64::from(width) * u64::from(height) * 3)
            .map(|i| ((i * 2_654_435_761 + 12_345) >> 7) as u8)
            .collect()
    }

    /// The control's hash of an image's values in pixel order, read back out of the patches: patch
    /// `(px, py)` is the `py * grid_w + px`-th, its values channel first.
    fn fnv(image: &ImagePatches, spec: &LongestEdgeSpec) -> u64 {
        let patch = spec.patch as usize;
        let (grid_w, grid_h) = (image.grid_w as usize, image.grid_h as usize);
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for y in 0..grid_h * patch {
            for x in 0..grid_w * patch {
                for channel in 0..3 {
                    let at = ((y / patch * grid_w + x / patch) * 3 + channel) * patch * patch
                        + y % patch * patch
                        + x % patch;
                    for byte in image.patches[at].to_le_bytes() {
                        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                    }
                }
            }
        }
        hash
    }

    /// **The processor is mtmd's, bit for bit**: the lines `image_processor_control.cpp` prints over
    /// llama.cpp's own source at 8f3abefc.
    ///
    /// **Mutation caught.** Another cubic constant, antialiasing, clipping to bytes, a resize from
    /// the scaled frame instead of the original, a side rounded half away from zero, a mean of
    /// another channel, or patches in merge-group order.
    #[test]
    fn every_frame_is_the_controls_bit_for_bit() {
        let cases: [(u32, u32, u32, u32, u64); 13] = [
            (28, 28, 28, 28, 0x0aa6_dc1f_d2e4_4fc7),
            (1, 1, 28, 28, 0x39f5_5709_69c1_429c),
            (29, 57, 56, 84, 0x4424_149b_0cd7_ac3e),
            (150, 110, 168, 112, 0xc21c_5c69_12cb_1063),
            (37, 91, 56, 112, 0xa450_4475_c34a_82c7),
            (640, 480, 644, 504, 0x4853_d7d4_3713_fb19),
            (1000, 700, 1008, 700, 0x25e9_a9a7_f18b_90b0),
            (1540, 1540, 1540, 1540, 0x4e0f_8500_6f3c_8799),
            (1541, 1000, 1540, 1008, 0xff85_426f_db43_e7ef),
            (3000, 200, 1540, 112, 0x4866_3170_dd38_b97b),
            (4000, 3000, 1540, 1176, 0xc3c4_33e0_e768_2ca1),
            (17, 3080, 28, 1540, 0xa57c_bee8_a2ce_009a),
            (2310, 1155, 1540, 784, 0x8044_a685_78d2_58fa),
        ];
        std::thread::scope(|scope| {
            for (width, height, to_w, to_h, want) in cases {
                scope.spawn(move || {
                    let image = longest_edge_patches(&pattern(width, height), width, height, &NANO)
                        .expect("patches");
                    assert_eq!((image.grid_w * 14, image.grid_h * 14), (to_w, to_h));
                    assert_eq!(fnv(&image, &NANO), want, "{width}x{height}");
                });
            }
        });
    }

    #[test]
    fn a_bad_frame_or_spec_is_refused_before_any_allocation() {
        fn refused(bytes: usize, w: u32, h: u32, spec: &LongestEdgeSpec) -> VisionPatchRefusal {
            longest_edge_patches(&vec![0; bytes], w, h, spec).expect_err("a refusal")
        }
        assert_eq!(refused(10, 4, 4, &NANO), VisionPatchRefusal::BadFrame);
        assert_eq!(refused(0, 0, 4, &NANO), VisionPatchRefusal::BadFrame);
        assert_eq!(
            refused(0, 1 << 13, 1 << 12, &NANO),
            VisionPatchRefusal::FrameTooLarge
        );
        for spec in [
            LongestEdgeSpec { patch: 0, ..NANO },
            LongestEdgeSpec {
                longest_edge: 1541,
                ..NANO
            },
        ] {
            assert_eq!(refused(3, 1, 1, &spec), VisionPatchRefusal::BadSpec);
        }
    }
}
