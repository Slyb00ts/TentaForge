// =============================================================================
// File: vision_patches.rs
// Description: `qwen-vl-patches` v1 (ADR-0065): an upright `rgb8` frame to the patch rows the Qwen 3.8 vision tower reads, bit for bit llama.cpp's mtmd preprocessing at 0eadefeb for the `qwen3vl_merger` projector: smart resize to multiples of `patch * merge`, Pillow-accurate bicubic (22-bit fixed point) onto a black canvas (`PAD_CEIL`), `(p / 255 - 0.5) / 0.5` in binary32, patches in 2x2 merge-group order.
// Example: let patches = qwen_vl_patches(&rgb, 1280, 720, &QWEN3_VL_SPEC)?;
// =============================================================================

/// The geometry a vision tower's preprocessing is built from (read from the model's `clip.*` keys).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionPatchSpec {
    /// `clip.vision.patch_size`.
    pub patch: u32,
    /// `clip.vision.spatial_merge_size`: a token covers `merge x merge` patches.
    pub merge: u32,
    /// Fewest merged tokens an image may take (mtmd's `set_limit_image_tokens` minimum).
    pub min_tokens: u32,
    /// Most merged tokens an image may take.
    pub max_tokens: u32,
    /// `clip.vision.image_mean` and `image_std`, the same for the three channels.
    pub mean: f32,
    pub std: f32,
}

/// Qwen 3.8's mmproj: patch 16, merge 2, between 8 and 4,096 tokens, mean = std = 0.5.
pub const QWEN3_VL_SPEC: VisionPatchSpec = VisionPatchSpec {
    patch: 16,
    merge: 2,
    min_tokens: 8,
    max_tokens: 4096,
    mean: 0.5,
    std: 0.5,
};

/// The values of one patch: `3 x patch x patch`, channel first then rows (the two temporal taps of the
/// Qwen3-VL convolution read this same image).
#[must_use]
pub const fn patch_values(spec: &VisionPatchSpec) -> usize {
    3 * (spec.patch as usize) * (spec.patch as usize)
}

/// Why a frame is not turned into patches. Content refusals only; nothing here is an internal error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionPatchRefusal {
    /// The spec has a zero patch, merge or token bound, or `min_tokens > max_tokens`.
    BadSpec,
    /// The frame has a zero side or its byte length is not `3 * width * height`.
    BadFrame,
    /// The frame is larger than the 2^24 pixels `image-decode` v1 admits, so a byte count would overflow.
    FrameTooLarge,
}

/// One image's patches, ready to be handed to the tower as one `FeatureWindowRepr`.
#[derive(Clone, Debug, PartialEq)]
pub struct ImagePatches {
    /// Patch columns before the 2x2 merge (a multiple of `merge`).
    pub grid_w: u32,
    /// Patch rows before the 2x2 merge (a multiple of `merge`).
    pub grid_h: u32,
    /// `grid_w * grid_h` patches of `3 x patch x patch` values, channel first, in the order their tower reads them:
    /// [`qwen_vl_patches`]'s in merge-group order (for each merged cell in row-major order, its `merge x merge`
    /// patches row-major), [`crate::longest_edge_patches`]'s row by row over the image.
    pub patches: Vec<f32>,
}

impl ImagePatches {
    /// The merged rows the tower answers: `(grid_w / merge) * (grid_h / merge)`, which is the number of
    /// `<|image_pad|>` positions the host expands the single pad to.
    #[must_use]
    pub fn merged_tokens(&self, spec: &VisionPatchSpec) -> u64 {
        (u64::from(self.grid_w) / u64::from(spec.merge.max(1)))
            * (u64::from(self.grid_h) / u64::from(spec.merge.max(1)))
    }
}

/// The most pixels of a frame either processor takes: `image-decode` v1's bound.
pub(crate) const MAX_FRAME_PIXELS: u64 = 1 << 24;

/// mtmd's `calc_size_preserved_ratio(size, patch * merge, min_pixels, max_pixels)` (transformers' `smart_resize`),
/// in the same binary32 steps: round each side to a multiple, then scale down by `beta` (floor) above the maximum or up
/// (ceil) below the minimum. Returns `(width, height)`.
///
/// # Errors
/// [`VisionPatchRefusal::BadSpec`] for a spec with a zero bound, [`VisionPatchRefusal::FrameTooLarge`] for a strip so long
/// that it passes the maximum at one merged cell of height or width.
pub fn smart_resize(
    width: u32,
    height: u32,
    spec: &VisionPatchSpec,
) -> Result<(u32, u32), VisionPatchRefusal> {
    let align = spec.patch.checked_mul(spec.merge).filter(|a| *a > 0);
    let Some(align) = align else {
        return Err(VisionPatchRefusal::BadSpec);
    };
    if spec.min_tokens == 0 || spec.min_tokens > spec.max_tokens {
        return Err(VisionPatchRefusal::BadSpec);
    }
    let area = u64::from(align) * u64::from(align);
    let min_pixels = u64::from(spec.min_tokens) * area;
    let max_pixels = u64::from(spec.max_tokens) * area;
    let f = align as f32;
    let round_by = |x: f32| ((x / f).round() as i64) * i64::from(align);
    let ceil_by = |x: f32| ((x / f).ceil() as i64) * i64::from(align);
    let floor_by = |x: f32| ((x / f).floor() as i64) * i64::from(align);
    let a = i64::from(align);
    let (h, w) = (i64::from(height), i64::from(width));
    let mut h_bar = a.max(round_by(height as f32));
    let mut w_bar = a.max(round_by(width as f32));
    if (h_bar * w_bar) as u64 > max_pixels {
        let beta = ((h * w) as f32 / max_pixels as f32).sqrt();
        h_bar = a.max(floor_by(height as f32 / beta));
        w_bar = a.max(floor_by(width as f32 / beta));
    } else if ((h_bar * w_bar) as u64) < min_pixels {
        let beta = (min_pixels as f32 / (h * w) as f32).sqrt();
        h_bar = ceil_by(height as f32 * beta);
        w_bar = ceil_by(width as f32 * beta);
    }
    // a side is at least one cell, so a strip that long is no smaller for being scaled
    if (h_bar * w_bar) as u64 > max_pixels {
        return Err(VisionPatchRefusal::FrameTooLarge);
    }
    match (u32::try_from(w_bar), u32::try_from(h_bar)) {
        (Ok(w_bar), Ok(h_bar)) => Ok((w_bar, h_bar)),
        _ => Err(VisionPatchRefusal::FrameTooLarge),
    }
}

/// Fixed-point precision of the Pillow resample: 32 bits - 8 (pixels) - 2 (headroom).
const PRECISION_BITS: u32 = 22;

/// Pillow's bicubic filter, `a = -0.5`, support 2.
fn bicubic(x: f64) -> f64 {
    let x = x.abs();
    let a = -0.5;
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// One axis of mtmd's `resize_pillow` plan: for each output index the first input index, the count, and `ksize`
/// fixed-point weights.
struct AxisPlan {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
}

fn axis_plan(in_size: usize, out_size: usize) -> Option<AxisPlan> {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = (support.ceil() as usize).checked_mul(2)?.checked_add(1)?;
    let mut pre = Vec::new();
    pre.try_reserve_exact(out_size.checked_mul(ksize)?).ok()?;
    pre.resize(out_size * ksize, 0.0_f64);
    let mut bounds = Vec::new();
    bounds.try_reserve_exact(out_size).ok()?;
    let ss = 1.0 / filterscale;
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = (((center + support + 0.5) as i64).max(0) as usize).min(in_size);
        let count = xmax.saturating_sub(xmin);
        let row = pre.get_mut(xx * ksize..(xx + 1) * ksize)?;
        let mut sum = 0.0;
        for (x, slot) in row.iter_mut().take(count).enumerate() {
            let w = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            *slot = w;
            sum += w;
        }
        if sum != 0.0 {
            for slot in row.iter_mut().take(count) {
                *slot /= sum;
            }
        }
        bounds.push((xmin, count));
    }
    let scale_fx = f64::from(1_u32 << PRECISION_BITS);
    let weights = pre
        .iter()
        .map(|w| (w * scale_fx + if *w < 0.0 { -0.5 } else { 0.5 }) as i32)
        .collect();
    Some(AxisPlan {
        ksize,
        bounds,
        weights,
    })
}

fn clip8(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// mtmd's `resize_pillow` with `RESIZE_ALGO_BICUBIC` on an `rgb8` image: horizontal pass into `u8` rows, then a vertical
/// pass, each accumulating `u8 * weight` in `i32` from a half-unit bias and shifting by 22, clipped to `u8`. A pass is
/// skipped when its size does not change.
fn resize_pillow_bicubic(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Option<Vec<u8>> {
    let bias = 1_i32 << (PRECISION_BITS - 1);
    let mut current: Vec<u8> = Vec::new();
    current.try_reserve_exact(src.len()).ok()?;
    current.extend_from_slice(src);
    let (mut width, mut height) = (src_w, src_h);
    if dst_w != width {
        let plan = axis_plan(width, dst_w)?;
        let mut out = Vec::new();
        out.try_reserve_exact(dst_w.checked_mul(height)?.checked_mul(3)?)
            .ok()?;
        for y in 0..height {
            let row = current.get(y * width * 3..(y + 1) * width * 3)?;
            for (xx, (xmin, count)) in plan.bounds.iter().enumerate() {
                let weights = plan.weights.get(xx * plan.ksize..xx * plan.ksize + count)?;
                let mut acc = [bias; 3];
                for (i, w) in weights.iter().enumerate() {
                    let px = row.get((xmin + i) * 3..(xmin + i) * 3 + 3)?;
                    for (a, v) in acc.iter_mut().zip(px) {
                        *a = a.wrapping_add(i32::from(*v).wrapping_mul(*w));
                    }
                }
                out.extend(acc.iter().map(|a| clip8(a >> PRECISION_BITS)));
            }
        }
        current = out;
        width = dst_w;
    }
    if dst_h != height {
        let plan = axis_plan(height, dst_h)?;
        let row_len = width * 3;
        let mut out = Vec::new();
        out.try_reserve_exact(row_len.checked_mul(dst_h)?).ok()?;
        let mut acc = vec![0_i32; row_len];
        for (ymin, count) in &plan.bounds {
            acc.fill(bias);
            let idx = out.len() / row_len;
            let weights = plan
                .weights
                .get(idx * plan.ksize..idx * plan.ksize + count)?;
            for (i, w) in weights.iter().enumerate() {
                let src_row = current.get((ymin + i) * row_len..(ymin + i + 1) * row_len)?;
                for (a, v) in acc.iter_mut().zip(src_row) {
                    *a = a.wrapping_add(i32::from(*v).wrapping_mul(*w));
                }
            }
            out.extend(acc.iter().map(|a| clip8(a >> PRECISION_BITS)));
        }
        current = out;
        height = dst_h;
    }
    let _ = height;
    Some(current)
}

/// mtmd's `img_tool::resize` with the default `PAD_CEIL` and a black pad colour: the same size is a copy; otherwise the
/// frame is resized (bicubic) to `ceil(src * min(scale_w, scale_h))` clamped to the target, and centred on a black
/// canvas of the target size (offsets by integer division). A smart-resized aspect that differs from the frame's gets
/// black borders.
fn resize_pad_ceil(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Option<Vec<u8>> {
    if (src_w, src_h) == (dst_w, dst_h) {
        return Some(src.to_vec());
    }
    let scale_w = dst_w as f32 / src_w as f32;
    let scale_h = dst_h as f32 / src_h as f32;
    let scale = scale_w.min(scale_h);
    let new_w = ((src_w as f32 * scale).ceil() as usize).min(dst_w);
    let new_h = ((src_h as f32 * scale).ceil() as usize).min(dst_h);
    let resized = resize_pillow_bicubic(src, src_w, src_h, new_w, new_h)?;
    let mut canvas = Vec::new();
    canvas
        .try_reserve_exact(dst_w.checked_mul(dst_h)?.checked_mul(3)?)
        .ok()?;
    canvas.resize(dst_w * dst_h * 3, 0_u8);
    let offset_x = (dst_w - new_w) / 2;
    let offset_y = (dst_h - new_h) / 2;
    for y in 0..new_h {
        let from = resized.get(y * new_w * 3..(y + 1) * new_w * 3)?;
        let at = ((y + offset_y) * dst_w + offset_x) * 3;
        canvas.get_mut(at..at + new_w * 3)?.copy_from_slice(from);
    }
    Some(canvas)
}

/// An upright `rgb8` frame to the Qwen vision tower's patches.
///
/// 1. [`smart_resize`] picks the target side lengths (multiples of `patch * merge`, between the token bounds).
/// 2. The frame is resized to it as mtmd does ([`resize_pad_ceil`]: Pillow bicubic onto a black canvas), unless it
///    already has that size.
/// 3. Each value is `(u / 255 - mean) / std` in binary32.
/// 4. Patches are cut `patch x patch`, channel first, and ordered in merge-group order.
///
/// # Errors
/// [`VisionPatchRefusal`] for a bad spec or frame; the buffers are sized from the checked target before they are
/// allocated, and an allocation that fails is [`VisionPatchRefusal::FrameTooLarge`].
pub fn qwen_vl_patches(
    rgb: &[u8],
    width: u32,
    height: u32,
    spec: &VisionPatchSpec,
) -> Result<ImagePatches, VisionPatchRefusal> {
    if width == 0 || height == 0 {
        return Err(VisionPatchRefusal::BadFrame);
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_FRAME_PIXELS {
        return Err(VisionPatchRefusal::FrameTooLarge);
    }
    if rgb.len() as u64 != pixels * 3 {
        return Err(VisionPatchRefusal::BadFrame);
    }
    let (target_w, target_h) = smart_resize(width, height, spec)?;
    let (src_w, src_h) = (width as usize, height as usize);
    let (dst_w, dst_h) = (target_w as usize, target_h as usize);
    let resized;
    let canvas: &[u8] = if (target_w, target_h) == (width, height) {
        rgb
    } else {
        resized = resize_pad_ceil(rgb, src_w, src_h, dst_w, dst_h)
            .ok_or(VisionPatchRefusal::FrameTooLarge)?;
        &resized
    };
    let patch = spec.patch as usize;
    let merge = spec.merge as usize;
    let grid_w = dst_w / patch;
    let grid_h = dst_h / patch;
    let per_patch = patch_values(spec);
    let mut patches = Vec::new();
    patches
        .try_reserve_exact(
            grid_w
                .checked_mul(grid_h)
                .and_then(|n| n.checked_mul(per_patch))
                .ok_or(VisionPatchRefusal::FrameTooLarge)?,
        )
        .map_err(|_| VisionPatchRefusal::FrameTooLarge)?;
    let value = |v: u8| (f32::from(v) / 255.0 - spec.mean) / spec.std;
    for cell_y in 0..grid_h / merge {
        for cell_x in 0..grid_w / merge {
            for dy in 0..merge {
                for dx in 0..merge {
                    let py = cell_y * merge + dy;
                    let px = cell_x * merge + dx;
                    for c in 0..3 {
                        for row in 0..patch {
                            for col in 0..patch {
                                let at = 3 * ((py * patch + row) * dst_w + px * patch + col) + c;
                                let v = canvas.get(at).ok_or(VisionPatchRefusal::BadFrame)?;
                                patches.push(value(*v));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(ImagePatches {
        grid_w: u32::try_from(grid_w).map_err(|_| VisionPatchRefusal::FrameTooLarge)?,
        grid_h: u32::try_from(grid_h).map_err(|_| VisionPatchRefusal::FrameTooLarge)?,
        patches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_rounds_to_multiples_of_32() {
        // 1280 x 720 is 40 x 22.5 cells: round() takes 22.5 half away from zero to 23 cells (736), 1280 stays.
        assert_eq!(smart_resize(1280, 720, &QWEN3_VL_SPEC), Ok((1280, 736)));
        assert_eq!(smart_resize(640, 640, &QWEN3_VL_SPEC), Ok((640, 640)));
    }

    #[test]
    fn a_tiny_image_is_scaled_up_to_the_minimum() {
        // 8 tokens * 1024 pixels = 8,192 pixels at least.
        let (w, h) = smart_resize(16, 16, &QWEN3_VL_SPEC).expect("size");
        assert!(w * h >= 8 * 1024, "{w}x{h}");
        assert_eq!((w % 32, h % 32), (0, 0));
    }

    #[test]
    fn a_huge_image_is_scaled_down_to_the_maximum() {
        let (w, h) = smart_resize(8000, 6000, &QWEN3_VL_SPEC).expect("size");
        assert!(u64::from(w) * u64::from(h) <= 4096 * 1024, "{w}x{h}");
        assert_eq!((w % 32, h % 32), (0, 0));
    }

    /// **A long picture keeps its shape within the pixel budget**, whatever its longer side: 4,000 x 3,000 is scaled to
    /// 2,336 x 1,760, a side of 146 patches. A strip that passes the budget at one cell of height is refused by name.
    ///
    /// **Mutation.** Answer such a strip its size: the tower then refuses it, a fault of the server to the client.
    #[test]
    fn a_long_image_keeps_its_shape_and_a_strip_past_the_budget_is_refused() {
        assert_eq!(smart_resize(4000, 3000, &QWEN3_VL_SPEC), Ok((2336, 1760)));
        assert_eq!(smart_resize(6000, 400, &QWEN3_VL_SPEC), Ok((6016, 416)));
        assert_eq!(smart_resize(400, 6000, &QWEN3_VL_SPEC), Ok((416, 6016)));
        for (width, height) in [(200_000, 20), (20, 200_000)] {
            assert_eq!(
                smart_resize(width, height, &QWEN3_VL_SPEC),
                Err(VisionPatchRefusal::FrameTooLarge)
            );
        }
    }

    #[test]
    fn patches_follow_the_merge_group_order_and_normalise() {
        // 64 x 64 stays 64 x 64: a 4 x 4 patch grid, 2 x 2 merged cells. Make every patch's pixels its own index.
        let (w, h) = (64usize, 64usize);
        let mut rgb = vec![0_u8; w * h * 3];
        for py in 0..4 {
            for px in 0..4 {
                for y in 0..16 {
                    for x in 0..16 {
                        for c in 0..3 {
                            let at = 3 * ((py * 16 + y) * w + px * 16 + x) + c;
                            if let Some(v) = rgb.get_mut(at) {
                                *v = (py * 4 + px) as u8 * 10;
                            }
                        }
                    }
                }
            }
        }
        // Below the 8-token minimum this would scale up, so take a spec with a smaller minimum.
        let spec = VisionPatchSpec {
            min_tokens: 1,
            ..QWEN3_VL_SPEC
        };
        let out = qwen_vl_patches(&rgb, 64, 64, &spec).expect("patches");
        assert_eq!((out.grid_w, out.grid_h), (4, 4));
        assert_eq!(out.merged_tokens(&spec), 4);
        let per = patch_values(&spec);
        assert_eq!(out.patches.len(), 16 * per);
        // Merge-group order: cell (0,0): patches 0, 1, 4, 5; cell (0,1): 2, 3, 6, 7; cell (1,0): 8, 9, 12, 13 ...
        let order = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];
        for (slot, patch_index) in order.iter().enumerate() {
            let first = out.patches.get(slot * per).copied().expect("value");
            let expect = ((*patch_index as u8 * 10) as f32 / 255.0 - 0.5) / 0.5;
            assert_eq!(first.to_bits(), expect.to_bits(), "slot {slot}");
        }
    }

    #[test]
    fn a_bad_frame_is_refused_before_any_allocation() {
        assert_eq!(
            qwen_vl_patches(&[0; 10], 4, 4, &QWEN3_VL_SPEC),
            Err(VisionPatchRefusal::BadFrame)
        );
        assert_eq!(
            qwen_vl_patches(&[], 0, 4, &QWEN3_VL_SPEC),
            Err(VisionPatchRefusal::BadFrame)
        );
    }

    /// The synthetic source of `evidence/TF-P02-104/qwen-vl-reference/resize_oracle.cpp`.
    fn pattern(w: usize, h: usize) -> Vec<u8> {
        (0..w * h * 3)
            .map(|i| (((i as u64) * 2_654_435_761 + 12_345) >> 7) as u8)
            .collect()
    }

    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    #[test]
    fn the_resize_equals_llama_cpps_at_0eadefeb_byte_for_byte() {
        // Hashes printed by resize_oracle.cpp, which is mtmd's img_tool::resize and resize_pillow verbatim
        // (Pillow bicubic, 22-bit fixed point, PAD_CEIL onto a black canvas).
        let cases: [(usize, usize, usize, usize, u64); 7] = [
            (150, 110, 160, 96, 0xf48a_a6e5_904a_42e6),
            (37, 91, 64, 64, 0xfd54_09ec_aa0c_3c13),
            (1000, 700, 224, 160, 0x5e06_f6c7_7033_d3c5),
            (64, 64, 64, 64, 0x2091_a444_96c2_4745),
            (200, 50, 96, 32, 0xf0cf_9929_a447_87d6),
            (640, 480, 320, 256, 0x3e5b_9b31_013c_5ae6),
            (33, 33, 128, 96, 0xc4e5_89b8_4030_ee9c),
        ];
        for (sw, sh, dw, dh, want) in cases {
            let out = resize_pad_ceil(&pattern(sw, sh), sw, sh, dw, dh).expect("resize");
            assert_eq!(out.len(), dw * dh * 3);
            assert_eq!(fnv(&out), want, "{sw}x{sh} -> {dw}x{dh}");
        }
    }
}
