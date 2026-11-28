// =============================================================================
// File: jpeg/geometry.rs
// Description: A JPEG frame's geometry (annex §D): the MCU grid, each component's padded block grid and sample plane, the block grid a non-interleaved scan covers, and how each component is upsampled to the luma grid.
// Example: let geometry = Geometry::new(&frame)?; let rows = geometry.band_rows();
// =============================================================================

use super::error::JpegError;

/// How a component's samples reach the luma grid (annex §E), from its factors
/// `(hs, vs) = (H_max / H, V_max / V)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Upsampling {
    /// `(1, 1)`: the samples are the grid's.
    None,
    /// `(2, 1)`: the triangle filter along rows.
    Horizontal,
    /// `(1, 2)`: the triangle filter along columns.
    Vertical,
    /// `(2, 2)`: along columns, rounded, then along rows.
    Both,
    /// Any other factors: each sample repeated `h` times along the row and `v` times down.
    Replicate {
        /// The horizontal factor.
        h: usize,
        /// The vertical factor.
        v: usize,
    },
}

/// One frame component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ComponentGeometry {
    /// Its identifier `C`.
    pub(crate) id: u8,
    /// Its sampling factors (1, 1 for the one component of a grey frame, whatever it declares).
    pub(crate) h: usize,
    pub(crate) v: usize,
    /// Its quantisation table selector.
    pub(crate) tq: u8,
    /// The padded block grid: `mcu_x · H` by `mcu_y · V` blocks.
    pub(crate) blocks_wide: usize,
    pub(crate) blocks_high: usize,
    /// The sample plane's row length, `8 · blocks_wide`.
    pub(crate) width: usize,
    /// The blocks a non-interleaved scan of it codes: `⌈X · H / (8 · H_max)⌉` by
    /// `⌈Y · V / (8 · V_max)⌉`.
    pub(crate) coded_wide: usize,
    pub(crate) coded_high: usize,
    pub(crate) upsampling: Upsampling,
}

/// The frame as the decoder lays it out.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) h_max: usize,
    pub(crate) v_max: usize,
    /// MCUs per row and MCU rows of an interleaved scan (for one component, blocks).
    pub(crate) mcu_x: usize,
    pub(crate) mcu_y: usize,
    components: [ComponentGeometry; 3],
    count: usize,
}

/// A frame header's component: identifier, `H`, `V`, `Tq`.
pub(crate) type FrameComponent = (u8, u8, u8, u8);

impl Geometry {
    /// The geometry of a frame of `width` × `height` with these components (one or three).
    ///
    /// # Errors
    /// `Unsupported` for sampling factors `image-decode` v1 does not decode (annex §E.2).
    pub(crate) fn new(
        width: usize,
        height: usize,
        frame: &[FrameComponent],
    ) -> Result<Self, JpegError> {
        let count = frame.len().min(3);
        let grey = count == 1;
        let factors = |c: &FrameComponent| {
            if grey {
                (1, 1)
            } else {
                (usize::from(c.1), usize::from(c.2))
            }
        };
        let h_max = frame.iter().map(|c| factors(c).0).max().unwrap_or(1);
        let v_max = frame.iter().map(|c| factors(c).1).max().unwrap_or(1);
        let mcu_x = width.div_ceil(8 * h_max);
        let mcu_y = height.div_ceil(8 * v_max);
        let mut components = [ComponentGeometry {
            id: 0,
            h: 1,
            v: 1,
            tq: 0,
            blocks_wide: 0,
            blocks_high: 0,
            width: 0,
            coded_wide: 0,
            coded_high: 0,
            upsampling: Upsampling::None,
        }; 3];
        for (slot, c) in components.iter_mut().zip(frame) {
            let (h, v) = factors(c);
            if h_max % h != 0 || v_max % v != 0 {
                return Err(JpegError::Unsupported(
                    "a JPEG whose sampling factors do not divide the largest",
                ));
            }
            let upsampling = match (h_max / h, v_max / v) {
                (1, 1) => Upsampling::None,
                (2, 1) => Upsampling::Horizontal,
                (1, 2) => Upsampling::Vertical,
                (2, 2) => Upsampling::Both,
                (h, v) => Upsampling::Replicate { h, v },
            };
            *slot = ComponentGeometry {
                id: c.0,
                h,
                v,
                tq: c.3,
                blocks_wide: mcu_x * h,
                blocks_high: mcu_y * v,
                width: mcu_x * h * 8,
                coded_wide: (width * h).div_ceil(8 * h_max),
                coded_high: (height * v).div_ceil(8 * v_max),
                upsampling,
            };
        }
        let geometry = Self {
            width,
            height,
            h_max,
            v_max,
            mcu_x,
            mcu_y,
            components,
            count,
        };
        geometry.check_family()?;
        Ok(geometry)
    }

    /// The sampling family `image-decode` v1 decodes (annex §E.2), beyond divisibility:
    ///
    /// 1. the first component has the largest factors in both directions;
    /// 2. a component filtered vertically (`vs = 2` with `hs` 1 or 2) has `V = 1`;
    /// 3. a replicated component does not share a frame of several MCU rows with a vertically
    ///    filtered one;
    /// 4. a replicated component with `V > 1` fits the decoder's row budget: its rows per MCU row
    ///    within `8 · vs · f`, `f` being 2 when the first component has a factor of 2 and the
    ///    component is subsampled, else 1, wherever the image needs them.
    fn check_family(&self) -> Result<(), JpegError> {
        let components = self.components();
        let refuse = |why| Err(JpegError::Unsupported(why));
        let Some(first) = components.first() else {
            return Ok(());
        };
        if first.h != self.h_max || first.v != self.v_max {
            return refuse("a JPEG whose first component is not sampled the most");
        }
        let vertical = components
            .iter()
            .any(|c| matches!(c.upsampling, Upsampling::Vertical | Upsampling::Both));
        for c in components {
            match c.upsampling {
                Upsampling::Vertical | Upsampling::Both if c.v != 1 => {
                    return refuse("a JPEG whose vertically filtered component has V above 1");
                }
                Upsampling::Replicate { v: vs, .. } => {
                    if vertical && self.mcu_y > 1 {
                        return refuse(
                            "a JPEG mixing replicated and vertically filtered components",
                        );
                    }
                    let f = if (first.h == 2 || first.v == 2) && (c.h != 1 || c.v != 1) {
                        2
                    } else {
                        1
                    };
                    let budget = 8 * vs * f;
                    let band = self.band_rows();
                    let last = self.height - (self.mcu_y.max(1) - 1) * band;
                    let needed = if self.mcu_y > 1 { band } else { last };
                    if c.v > f && needed > budget {
                        return refuse("a JPEG whose replicated component exceeds the row budget");
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The frame's components, in frame order.
    pub(crate) fn components(&self) -> &[ComponentGeometry] {
        self.components.get(..self.count).unwrap_or_default()
    }

    /// Luma-grid rows per MCU row.
    pub(crate) const fn band_rows(&self) -> usize {
        8 * self.v_max
    }

    /// The luma grid's padded row length.
    pub(crate) const fn padded_width(&self) -> usize {
        8 * self.h_max * self.mcu_x
    }
}
