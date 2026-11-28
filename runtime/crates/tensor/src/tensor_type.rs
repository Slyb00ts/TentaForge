// =============================================================================
// File: tensor_type.rs
// Description: The logical tensor type, its handle, and the explicit view whose aliasing and
//              materialization cost are readable from the value itself.
// Example: let aliasing = left.aliasing(&right);
// =============================================================================

use crate::error::{TensorError, TensorResult};
use crate::shape::{Shape, ShapeExpr};
use std::collections::BTreeSet;
use std::fmt;
use tenta_core_types::{TensorId, TensorVersion};
use tenta_quant::{BlockShape, ElementType, NumericRegistry, ResolvedElement};

/// The name of one logical axis.
///
/// Roles are named, not enumerated: a model family that needs an axis nobody has named yet gets
/// one without a change to this crate, and two axes of a tensor can still never share a name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AxisName {
    text: String,
}

impl AxisName {
    pub fn new(text: &str) -> TensorResult<Self> {
        let legal = !text.is_empty()
            && text
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-');
        if legal {
            Ok(Self {
                text: text.to_owned(),
            })
        } else {
            Err(TensorError::MalformedAxisName)
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.text
    }
}

impl fmt::Display for AxisName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text)
    }
}

/// What the axes of a tensor mean, in order.
///
/// This is the *logical* layout: which axis is the batch, which is the sequence, which is the
/// head. It says nothing about how the bytes are ordered in memory, which is a plan decision and
/// lives in the view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogicalLayout {
    axes: Vec<AxisName>,
}

impl LogicalLayout {
    /// Builds a layout, refusing a repeated axis name.
    ///
    /// Two axes with one name would make every relation that mentions it ambiguous, and the
    /// ambiguity would be resolved differently by whoever read it first.
    pub fn new(axes: Vec<AxisName>) -> TensorResult<Self> {
        let unique: BTreeSet<&AxisName> = axes.iter().collect();
        if unique.len() != axes.len() {
            return Err(TensorError::DuplicateAxisName);
        }
        Ok(Self { axes })
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.axes.len()
    }
}

/// The sparsity a tensor declares, if it declares any.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SparsitySpec {
    /// `n` of every `m` consecutive elements are non-zero — the 2:4 family.
    StructuredNM { n: u32, m: u32 },
    /// Whole blocks are present or absent.
    Blocked(BlockShape),
}

impl SparsitySpec {
    /// A structured pattern, refusing one that is not a pattern: `n` must be positive and smaller
    /// than `m`, or the tensor is either dense or empty and should say so.
    pub fn structured(n: u32, m: u32) -> TensorResult<Self> {
        if n == 0 || n >= m {
            return Err(TensorError::MalformedSparsity { n, m });
        }
        Ok(Self::StructuredNM { n, m })
    }
}

/// A tensor type as a graph declares it, before the registry has been asked what its element is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorTypeDraft {
    pub shape: ShapeExpr,
    pub element: ElementType,
    pub logical_layout: LogicalLayout,
    pub sparsity: Option<SparsitySpec>,
}

/// A tensor as the graph sees it: semantics, never allocation.
///
/// There is no address here, no device, no memory space and no pointer. Physical location is not
/// semantics, so a tensor type cannot carry one — and a lowering that wanted to record where a
/// tensor lives has to say so somewhere that a verifier can see it.
///
/// The element is resolved when the type is built, not when somebody finally tries to use it. That
/// is what makes "an unregistered `Custom` is refused before planning" true of the type rather than
/// of a caller who remembers: there is no constructor that skips the registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorType {
    shape: ShapeExpr,
    element: ElementType,
    logical_layout: LogicalLayout,
    sparsity: Option<SparsitySpec>,
    element_bits: Option<u32>,
}

impl TensorType {
    /// Builds a tensor type, resolving its element and refusing a layout that does not name every
    /// axis of the shape.
    ///
    /// The width of one element comes out of the resolution and is kept, so every view of this
    /// tensor measures itself in the same units. A `Custom` element resolves — its semantics must
    /// be registered — but has no width here: nothing in this crate knows how a custom code is laid
    /// out in memory, and the lowering rule that does belongs to the card that registered it.
    pub fn validate(draft: TensorTypeDraft, registry: &NumericRegistry) -> TensorResult<Self> {
        if draft.logical_layout.rank() != draft.shape.rank() {
            return Err(TensorError::LayoutRankMismatch {
                shape: draft.shape.rank(),
                layout: draft.logical_layout.rank(),
            });
        }
        let element_bits = match registry.resolve_element(&draft.element)? {
            ResolvedElement::Float(descriptor) | ResolvedElement::Integer(descriptor) => {
                Some(u32::from(descriptor.storage_bits()))
            }
            ResolvedElement::Complex { component } => Some(
                u32::from(component.storage_bits())
                    .checked_mul(2)
                    .ok_or(TensorError::ViewArithmeticOverflow)?,
            ),
            ResolvedElement::Boolean => Some(1),
            ResolvedElement::Quantized(spec) => Some(u32::from(
                spec.storage().descriptor(registry)?.storage_bits(),
            )),
            ResolvedElement::Custom(_) => None,
        };
        Ok(Self {
            shape: draft.shape,
            element: draft.element,
            logical_layout: draft.logical_layout,
            sparsity: draft.sparsity,
            element_bits,
        })
    }

    /// The width of one element, or `None` for a `Custom` element whose layout this crate does not
    /// know.
    #[must_use]
    pub const fn element_bits(&self) -> Option<u32> {
        self.element_bits
    }

    #[must_use]
    pub const fn shape(&self) -> &ShapeExpr {
        &self.shape
    }

    /// What one element of this tensor is.
    ///
    /// The architecture names the element as one of the four things a tensor type *is*, so it is
    /// readable: a kernel-selection or lowering card decides on the element, and reading it here is
    /// the difference between acting on the declared type and re-deriving it from somewhere else.
    #[must_use]
    pub const fn element(&self) -> &ElementType {
        &self.element
    }

    #[must_use]
    pub const fn sparsity(&self) -> Option<&SparsitySpec> {
        self.sparsity.as_ref()
    }
}

/// A tensor's identity, type and version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorHandle {
    id: TensorId,
    tensor_type: TensorType,
    version: TensorVersion,
}

impl TensorHandle {
    #[must_use]
    pub const fn new(id: TensorId, tensor_type: TensorType, version: TensorVersion) -> Self {
        Self {
            id,
            tensor_type,
            version,
        }
    }

    #[must_use]
    pub const fn id(&self) -> TensorId {
        self.id
    }

    #[must_use]
    pub const fn tensor_type(&self) -> &TensorType {
        &self.tensor_type
    }

    /// The version of the tensor this handle names.
    ///
    /// Identity and version are two fields of the handle in the architecture, and a consumer that
    /// can read one but not the other cannot tell a republished tensor from the one it bound to.
    #[must_use]
    pub const fn version(&self) -> TensorVersion {
        self.version
    }
}

/// The step between consecutive elements along each axis, in bits.
///
/// Bits rather than bytes because this workspace registers storage formats narrower than a byte —
/// four-, three- and two-bit codes among them — and a byte stride cannot address one element of
/// those. Which formats those are is not written down here: the test sweeps the registry's own list
/// of standard aliases, so a sub-byte format added there is covered without a count being edited.
/// Signed, because a reversed axis is a legal view and pretending otherwise would push the reversal
/// into a hidden copy.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Strides {
    steps: Vec<i64>,
}

impl Strides {
    #[must_use]
    pub fn new(steps: Vec<i64>) -> Self {
        Self { steps }
    }

    /// The row-major bit strides of a shape, which is what a freshly materialized tensor has.
    pub fn contiguous(shape: &Shape, element_bits: u32) -> TensorResult<Self> {
        let mut steps = vec![0_i64; shape.rank()];
        let mut step = i64::from(element_bits);
        for axis in (0..shape.rank()).rev() {
            let slot = steps
                .get_mut(axis)
                .ok_or(TensorError::ViewArithmeticOverflow)?;
            *slot = step;
            let extent =
                i64::try_from(shape.dim(axis)?).map_err(|_| TensorError::ViewArithmeticOverflow)?;
            step = step
                .checked_mul(extent)
                .ok_or(TensorError::ViewArithmeticOverflow)?;
        }
        Ok(Self { steps })
    }

    #[must_use]
    pub fn steps(&self) -> &[i64] {
        &self.steps
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.steps.len()
    }
}

/// What a view is allowed to do with the bytes it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AccessMode {
    ReadOnly,
    ReadWrite,
    WriteOnly,
}

impl AccessMode {
    #[must_use]
    pub const fn writes(self) -> bool {
        matches!(self, Self::ReadWrite | Self::WriteOnly)
    }
}

/// How two views relate.
///
/// Every answer is a value the planner can branch on. `MayOverlap` is deliberately conservative:
/// it is the honest answer whenever the byte ranges intersect, and a planner that needs more than
/// "may" has to prove it with something stronger than a stride pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aliasing {
    /// Different tensors. Whether two distinct tensors share physical bytes is a memory-runtime
    /// question about allocations, not a tensor-type question, and this crate does not pretend to
    /// answer it.
    DistinctTensors,
    /// The same tensor, and the bit ranges do not intersect.
    Disjoint,
    /// The same tensor, same offset, same shape and same strides: the two views are the same view.
    Identical,
    /// The same tensor and intersecting bit ranges.
    MayOverlap { first_shared_bit: u64 },
}

impl Aliasing {
    /// Whether the two views can touch the same bit. A transpose or a reshape that answers `true`
    /// here has not hidden anything; that is the point of the type.
    #[must_use]
    pub const fn may_share_bits(self) -> bool {
        matches!(self, Self::Identical | Self::MayOverlap { .. })
    }
}

/// An explicit view of a tensor.
///
/// Slice, transpose and reshape all produce one of these, and all three keep their cost and their
/// aliasing visible: the offset, shape, strides and access mode are the value, so a view that
/// overlaps another is recognizable by asking, and a reshape that would need a copy refuses
/// instead of making one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorView {
    base: TensorHandle,
    offset_bits: u64,
    shape: Shape,
    strides: Strides,
    element_bits: u32,
    access: AccessMode,
}

impl TensorView {
    /// Builds a view over a tensor.
    ///
    /// The element width is **not** a parameter: it is read from the tensor being viewed, so two
    /// views of one tensor cannot declare different widths and have the overlap arithmetic follow
    /// whichever was written last.
    ///
    /// Refuses a stride vector that does not match the shape, an element whose width this crate
    /// does not know, arithmetic that would not fit, and a self-overlapping view opened for
    /// writing — the last because two elements of one write mapping to one bit has no defined
    /// result.
    pub fn new(
        base: TensorHandle,
        offset_bits: u64,
        shape: Shape,
        strides: Strides,
        access: AccessMode,
    ) -> TensorResult<Self> {
        if strides.rank() != shape.rank() {
            return Err(TensorError::RankMismatch {
                expected: shape.rank(),
                found: strides.rank(),
            });
        }
        let element_bits = base
            .tensor_type()
            .element_bits()
            .ok_or(TensorError::ElementWidthUnknown)?;
        let view = Self {
            base,
            offset_bits,
            shape,
            strides,
            element_bits,
            access,
        };
        let _ = view.footprint()?;
        if access.writes() && view.is_self_overlapping()? {
            return Err(TensorError::SelfOverlappingWriteView);
        }
        Ok(view)
    }

    #[must_use]
    pub const fn offset_bits(&self) -> u64 {
        self.offset_bits
    }

    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    #[must_use]
    pub const fn element_bits(&self) -> u32 {
        self.element_bits
    }

    /// The half-open bit range this view can touch, or `None` when it names no elements.
    fn footprint(&self) -> TensorResult<Option<BitRange>> {
        if self.shape.element_count()? == 0 {
            return Ok(None);
        }
        let mut low = i128::from(self.offset_bits);
        let mut high = i128::from(self.offset_bits);
        for axis in 0..self.shape.rank() {
            let extent = self.shape.dim(axis)?;
            let stride = i128::from(
                *self
                    .strides
                    .steps()
                    .get(axis)
                    .ok_or(TensorError::ViewArithmeticOverflow)?,
            );
            let span = stride
                .checked_mul(i128::from(extent.saturating_sub(1)))
                .ok_or(TensorError::ViewArithmeticOverflow)?;
            if span < 0 {
                low = low
                    .checked_add(span)
                    .ok_or(TensorError::ViewArithmeticOverflow)?;
            } else {
                high = high
                    .checked_add(span)
                    .ok_or(TensorError::ViewArithmeticOverflow)?;
            }
        }
        let end = high
            .checked_add(i128::from(self.element_bits))
            .ok_or(TensorError::ViewArithmeticOverflow)?;
        if low < 0 {
            return Err(TensorError::ViewOutOfBounds);
        }
        let start = u64::try_from(low).map_err(|_| TensorError::ViewArithmeticOverflow)?;
        let end = u64::try_from(end).map_err(|_| TensorError::ViewArithmeticOverflow)?;
        Ok(Some(BitRange { start, end }))
    }

    /// Whether two elements of this view can land on the same bit.
    ///
    /// A zero stride over an axis longer than one is the obvious case — a broadcast. The general
    /// case is checked by the standard nesting test: sorted by absolute stride, each axis must
    /// step past everything the axes below it can cover.
    pub fn is_self_overlapping(&self) -> TensorResult<bool> {
        let mut axes: Vec<(u64, u64)> = Vec::with_capacity(self.shape.rank());
        for axis in 0..self.shape.rank() {
            let extent = self.shape.dim(axis)?;
            if extent <= 1 {
                continue;
            }
            let stride = *self
                .strides
                .steps()
                .get(axis)
                .ok_or(TensorError::ViewArithmeticOverflow)?;
            if stride == 0 {
                return Ok(true);
            }
            axes.push((stride.unsigned_abs(), extent));
        }
        axes.sort_unstable();
        let mut covered = u64::from(self.element_bits);
        for (stride, extent) in axes {
            if stride < covered {
                return Ok(true);
            }
            let span = stride
                .checked_mul(extent - 1)
                .ok_or(TensorError::ViewArithmeticOverflow)?;
            covered = covered
                .checked_add(span)
                .ok_or(TensorError::ViewArithmeticOverflow)?;
        }
        Ok(false)
    }

    /// Whether the view is exactly the row-major layout of its own shape.
    pub fn is_contiguous(&self) -> TensorResult<bool> {
        Ok(Strides::contiguous(&self.shape, self.element_bits)? == self.strides)
    }

    /// How this view relates to another.
    pub fn aliasing(&self, other: &Self) -> Aliasing {
        if self.base.id() != other.base.id() {
            return Aliasing::DistinctTensors;
        }
        if self.offset_bits == other.offset_bits
            && self.shape == other.shape
            && self.strides == other.strides
        {
            return Aliasing::Identical;
        }
        let (Ok(Some(left)), Ok(Some(right))) = (self.footprint(), other.footprint()) else {
            // A view that names no elements touches nothing; a view whose footprint does not
            // compute never became a value, because `new` checked it.
            return Aliasing::Disjoint;
        };
        let start = left.start.max(right.start);
        if start < left.end.min(right.end) {
            Aliasing::MayOverlap {
                first_shared_bit: start,
            }
        } else {
            Aliasing::Disjoint
        }
    }

    /// Whether the two views may touch the same bit with at least one of them writing.
    #[must_use]
    pub fn write_conflicts_with(&self, other: &Self) -> bool {
        (self.access.writes() || other.access.writes()) && self.aliasing(other).may_share_bits()
    }

    /// A slice along one axis. The result names a subset of the same bits and says so.
    pub fn slice(&self, axis: usize, start: u64, length: u64) -> TensorResult<Self> {
        let extent = self.shape.dim(axis)?;
        let end = start
            .checked_add(length)
            .ok_or(TensorError::ViewArithmeticOverflow)?;
        if end > extent {
            return Err(TensorError::ViewOutOfBounds);
        }
        let stride = i128::from(
            *self
                .strides
                .steps()
                .get(axis)
                .ok_or(TensorError::ViewArithmeticOverflow)?,
        );
        let offset = i128::from(self.offset_bits)
            .checked_add(
                stride
                    .checked_mul(i128::from(start))
                    .ok_or(TensorError::ViewArithmeticOverflow)?,
            )
            .ok_or(TensorError::ViewArithmeticOverflow)?;
        if offset < 0 {
            return Err(TensorError::ViewOutOfBounds);
        }
        let mut dims = self.shape.dims().to_vec();
        let slot = dims.get_mut(axis).ok_or(TensorError::AxisOutOfRange {
            axis,
            rank: self.shape.rank(),
        })?;
        *slot = length;
        Self::new(
            self.base.clone(),
            u64::try_from(offset).map_err(|_| TensorError::ViewArithmeticOverflow)?,
            Shape::new(dims),
            self.strides.clone(),
            self.access,
        )
    }

    /// A transposed view. The bits are the same bits, and `aliasing` will say so.
    pub fn transpose(&self, permutation: &[usize]) -> TensorResult<Self> {
        if permutation.len() != self.shape.rank() {
            return Err(TensorError::RankMismatch {
                expected: self.shape.rank(),
                found: permutation.len(),
            });
        }
        let unique: BTreeSet<usize> = permutation.iter().copied().collect();
        if unique.len() != permutation.len() || unique.iter().any(|axis| *axis >= permutation.len())
        {
            return Err(TensorError::MalformedPermutation);
        }
        let mut dims = Vec::with_capacity(permutation.len());
        let mut steps = Vec::with_capacity(permutation.len());
        for axis in permutation {
            dims.push(self.shape.dim(*axis)?);
            steps.push(
                *self
                    .strides
                    .steps()
                    .get(*axis)
                    .ok_or(TensorError::ViewArithmeticOverflow)?,
            );
        }
        Self::new(
            self.base.clone(),
            self.offset_bits,
            Shape::new(dims),
            Strides::new(steps),
            self.access,
        )
    }

    /// A reshaped view, refused when it would need a copy.
    ///
    /// This is the rule the architecture states as "views are explicit": a reshape of a
    /// non-contiguous view is a materialization, it costs a pass over the data, and it must appear
    /// in the plan as one. Returning a copied buffer from something that looks like a view is how
    /// that cost goes missing.
    pub fn try_reshape(&self, shape: Shape) -> TensorResult<Self> {
        if shape.element_count()? != self.shape.element_count()? {
            return Err(TensorError::ReshapeElementCountMismatch {
                from: self.shape.element_count()?,
                to: shape.element_count()?,
            });
        }
        if !self.is_contiguous()? {
            return Err(TensorError::ReshapeRequiresMaterialization);
        }
        let strides = Strides::contiguous(&shape, self.element_bits)?;
        Self::new(
            self.base.clone(),
            self.offset_bits,
            shape,
            strides,
            self.access,
        )
    }
}

/// A half-open range of bits, internal to the aliasing answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BitRange {
    start: u64,
    end: u64,
}

/// A view cannot be assembled around its own checks.
///
/// `TensorView::new` is what refuses a stride vector that does not match the shape, a zero element
/// width, arithmetic that does not fit and a self-overlapping view opened for writing. The fields
/// are private, so a caller that would rather not be told any of that has no other way to build
/// one.
///
/// ```compile_fail
/// use tenta_core_types::{TensorId, TensorVersion};
/// use tenta_tensor::shape::Shape;
/// use tenta_tensor::tensor_type::{AccessMode, Strides, TensorHandle, TensorType, TensorView};
///
/// # fn main() {
/// let base: TensorHandle = unimplemented!();
/// let overlapping = TensorView {
///     base,
///     offset_bits: 0,
///     shape: Shape::new(vec![4, 8]),
///     strides: Strides::new(vec![0, 32]),
///     element_bits: 32,
///     access: AccessMode::ReadWrite,
/// };
/// # }
/// ```
pub mod a_view_cannot_skip_its_own_checks {}
