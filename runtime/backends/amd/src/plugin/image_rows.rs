// =============================================================================
// File: image_rows.rs
// Description: The AMD plugin's side of a text model's image rows (ABI 38 `attach_tower`, ADR-0065
//              §4): the profile's image placeholder, the rows an admitted prompt call stages, and
//              the order in which a pairing is refused. The substitution rule itself (the runs, the
//              consumed count and their refusals) is `tenta_schedule::image_rows`, shared with the
//              CPU backend since TF-P02-104 slice 4, and re-exported here under its old names.
// Example: let plan = plan_call(&tokens, QWEN35_IMAGE_PAD_TOKEN, first, held, &windows)?;
// =============================================================================

//! **The rule is shared, the reading is the plugin's.** [`plan_call`] admits a prompt call against a
//! seat's consumed count and its tower seat's windows ([`tenta_schedule::image_rows`]); this module
//! reads the rows a plan names under the backend's lock ([`SeatFeed`], [`ImageFeed`]) and admits a
//! pairing in the amendment's order ([`admit_attachment`]). **A seat with an attached tower and no
//! row left refuses a pad**; a text model with no tower attached embeds the pad token's ordinary
//! row, as before (the text-only road is untouched).

pub(crate) use tenta_schedule::image_rows::{
    CallPlan, ImageCursor as SeatRows, NEMOCHONK_IMAGE_PAD_TOKEN, QWEN35_IMAGE_PAD_TOKEN,
    WindowGrid, admit_step, plan_call,
};

/// **The image placeholder of a model of `architecture`**, or `None` for a model that takes no image
/// rows (ADR-0065 §4: the manifest's `image_embedding_token`, here a profile-level constant).
#[must_use]
pub(crate) fn image_embedding_token(architecture: &str) -> Option<u32> {
    match architecture {
        "qwen35" => Some(QWEN35_IMAGE_PAD_TOKEN),
        "nemochonk" => Some(NEMOCHONK_IMAGE_PAD_TOKEN),
        _ => None,
    }
}

/// **One seat's part of an admitted prompt call**: its slot, the sequence index of the call's
/// first token, the plan, and the half rows its segments take, in segment order (`plan.rows()` rows
/// of the text model's hidden width), read from the tower seat's region under the backend's lock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SeatFeed {
    pub slot: u32,
    pub first: usize,
    pub plan: CallPlan,
    pub rows: Vec<u16>,
}

/// **The image rows of one admitted prompt call** on a text model with an attached tower, one entry
/// per chunk of the call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ImageFeed {
    pub seats: Vec<SeatFeed>,
}

impl ImageFeed {
    /// Whether the call substitutes a row or opens a run anywhere.
    #[must_use]
    pub fn substitutes(&self) -> bool {
        self.seats
            .iter()
            .any(|seat| !seat.plan.segments.is_empty() || !seat.plan.runs.is_empty())
    }
}

/// **What `attach_tower` reads of the second model** (ABI 38): whether it is a vision tower, its row
/// width and seats, whether any seat holds a region, and whether another text model holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TowerFacts {
    pub is_tower: bool,
    pub row_width: usize,
    pub seats: usize,
    pub holds_rows: bool,
    pub lent_elsewhere: bool,
}

/// **Where a text model's cards stand, as `attach_tower` reads it** (ABI 38): which of them a
/// prompt call's image rows can reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TextPlacement {
    /// One whole model on one card: its one lookup takes the rows, wherever the tower is. So does
    /// NemoChonk Nano over its cards, whose embeddings the host writes for the first one.
    OneCard,
    /// **A tensor group in this process** (ABI 23 group 25): every rank runs every layer and embeds
    /// the whole pass into its own replicated residual, so every rank takes the same rows. Taken
    /// only while the tower is resident on rank zero's card (`tower_on_rank_zero`), the card the
    /// group's first rank and its host's rows share.
    TensorGroup { tower_on_rank_zero: bool },
    /// A model spanned by layer range (ABI 21 group 23): a stage handoff carries no image run.
    PipelineSpan,
    /// A member of a tensor group across processes (ABI 25 group 27): the other members' hosts
    /// are never handed the rows.
    Member,
}

impl TextPlacement {
    /// **The placement of a text model** from its load: a member of a group across processes
    /// whatever else holds; then an in-process tensor group of its `stages` other ranks; then a
    /// pipeline span; else one card. `text_card` and `tower_card` are the `gpu_id`s of the text
    /// model's loading card (a group's rank zero) and of the tower's card.
    #[must_use]
    pub(crate) const fn of(
        member: bool,
        tensor: bool,
        stages: usize,
        text_card: u64,
        tower_card: u64,
    ) -> Self {
        if member {
            Self::Member
        } else if tensor {
            Self::TensorGroup {
                tower_on_rank_zero: text_card == tower_card,
            }
        } else if stages > 0 {
            Self::PipelineSpan
        } else {
            Self::OneCard
        }
    }
}

/// **What `attach_tower` reads of the first model** (ABI 38): its image placeholder, whether its
/// engine writes image rows, where its cards stand, its hidden width and seats, whether any seat
/// holds positions, and whether it already reads this very tower.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextFacts {
    pub image_token: Option<u32>,
    pub writes_rows: bool,
    pub placement: TextPlacement,
    pub hidden: usize,
    pub seats: usize,
    pub holds_positions: bool,
    pub attached_to_this_tower: bool,
}

/// **Why `attach_tower` was refused** (ABI 38 §3), every one `INVALID` by name with no effect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AttachRefusal {
    NotATower,
    TextWithoutImages,
    OnAGroup(TextPlacement),
    Mismatch { row_width: usize, hidden: usize },
    Seats { tower: usize, text: usize },
    Busy,
}

impl AttachRefusal {
    /// The refusal's stable name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::NotATower => "tower-not-a-tower",
            Self::TextWithoutImages => "text-without-images",
            Self::OnAGroup(_) => "tower-on-a-group",
            Self::Mismatch { .. } => "tower-mismatch",
            Self::Seats { .. } => "tower-seats",
            Self::Busy => "attach-busy",
        }
    }
}

impl std::fmt::Display for AttachRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = self.name();
        match self {
            Self::NotATower => write!(f, "{name}: the second model is not a vision tower"),
            Self::TextWithoutImages => write!(
                f,
                "{name}: the first model has no image placeholder (a model of the Qwen 3.5 family \
                 on the mixed engine and NemoChonk Nano in blocks of rows take image rows)"
            ),
            Self::OnAGroup(TextPlacement::TensorGroup { .. }) => write!(
                f,
                "{name}: image rows are substituted on every rank of a tensor group in one process \
                 while the tower is resident on rank zero's card, and this tower is on another"
            ),
            Self::OnAGroup(TextPlacement::PipelineSpan) => write!(
                f,
                "{name}: image rows on a model spanned by layer range are not written (a stage \
                 handoff carries no image run)"
            ),
            Self::OnAGroup(TextPlacement::Member) => write!(
                f,
                "{name}: image rows on a member of a tensor group across processes are not \
                 written (the other members' hosts are never handed the rows)"
            ),
            Self::OnAGroup(TextPlacement::OneCard) => {
                write!(f, "{name}: the text model's cards take no image row")
            }
            Self::Mismatch { row_width, hidden } => write!(
                f,
                "{name}: the tower's rows are {row_width} half values wide and the text model's \
                 hidden width is {hidden}"
            ),
            Self::Seats { tower, text } => write!(
                f,
                "{name}: the tower holds {tower} seats and the text model {text}"
            ),
            Self::Busy => write!(
                f,
                "{name}: a text seat holds positions, a tower seat holds a region, or the tower is \
                 attached to another text model"
            ),
        }
    }
}

/// **Admits a pairing** in the amendment's order: `tower-not-a-tower`, `text-without-images`,
/// `tower-on-a-group` (a pipeline span, a member of a group across processes, or an in-process
/// tensor group whose tower is not on rank zero's card; one card and an in-process group with the
/// tower on rank zero's card are admitted), `tower-mismatch` (rows are half on this backend, the text engine's operand
/// type, so the width is what can differ), `tower-seats`; a pairing that already stands is answered
/// again; then `attach-busy`.
///
/// # Errors
/// The first [`AttachRefusal`] that holds.
pub(crate) fn admit_attachment(text: &TextFacts, tower: &TowerFacts) -> Result<(), AttachRefusal> {
    if !tower.is_tower {
        return Err(AttachRefusal::NotATower);
    }
    if text.image_token.is_none() || !text.writes_rows {
        return Err(AttachRefusal::TextWithoutImages);
    }
    match text.placement {
        TextPlacement::OneCard
        | TextPlacement::TensorGroup {
            tower_on_rank_zero: true,
        } => {}
        refused @ (TextPlacement::TensorGroup { .. }
        | TextPlacement::PipelineSpan
        | TextPlacement::Member) => return Err(AttachRefusal::OnAGroup(refused)),
    }
    if tower.row_width != text.hidden {
        return Err(AttachRefusal::Mismatch {
            row_width: tower.row_width,
            hidden: text.hidden,
        });
    }
    if tower.seats < text.seats {
        return Err(AttachRefusal::Seats {
            tower: tower.seats,
            text: text.seats,
        });
    }
    if text.holds_positions {
        return Err(AttachRefusal::Busy);
    }
    if text.attached_to_this_tower {
        return Ok(());
    }
    if tower.holds_rows || tower.lent_elsewhere {
        return Err(AttachRefusal::Busy);
    }
    Ok(())
}

/// **Admits a detach**: refused `attach-busy` while a text seat holds positions that consumed rows.
///
/// # Errors
/// [`AttachRefusal::Busy`].
pub(crate) fn admit_detach(consumed_any: bool, holds_positions: bool) -> Result<(), AttachRefusal> {
    if consumed_any && holds_positions {
        return Err(AttachRefusal::Busy);
    }
    Ok(())
}

/// **A half value widened to `f32`, exactly** (every half is an `f32`): the bits of the image row
/// the text model's `f32` residual takes where the embedding lookup would have written. NaN keeps
/// its payload's top bits and stays a NaN.
#[must_use]
pub(crate) const fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let mantissa = (bits & 0x3ff) as u32;
    let widened = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            // a subnormal half: normalize its mantissa into the f32 exponent range
            let shift = mantissa.leading_zeros() - 21;
            let mantissa = (mantissa << shift) & 0x3ff;
            sign | ((127 - 15 + 1 - shift) << 23) | (mantissa << 13)
        }
        0x1f => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 127 - 15) << 23) | (mantissa << 13),
    };
    f32::from_bits(widened)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text() -> TextFacts {
        TextFacts {
            image_token: Some(QWEN35_IMAGE_PAD_TOKEN),
            writes_rows: true,
            placement: TextPlacement::OneCard,
            hidden: 5120,
            seats: 2,
            holds_positions: false,
            attached_to_this_tower: false,
        }
    }

    fn tower() -> TowerFacts {
        TowerFacts {
            is_tower: true,
            row_width: 5120,
            seats: 2,
            holds_rows: false,
            lent_elsewhere: false,
        }
    }

    fn refusal(text: TextFacts, tower: TowerFacts) -> Option<&'static str> {
        admit_attachment(&text, &tower)
            .err()
            .map(|refused| refused.name())
    }

    /// **Every attach refusal by name, in the amendment's order**: each rule broken alone, then two
    /// at once answered by the earlier one; a pairing that stands is answered again even while its
    /// seats are busy; a detach is busy only while consumed rows stand in held positions.
    #[test]
    fn every_attach_refusal_is_named_in_order() {
        assert_eq!(refusal(text(), tower()), None);
        let not_a_tower = TowerFacts {
            is_tower: false,
            ..tower()
        };
        assert_eq!(refusal(text(), not_a_tower), Some("tower-not-a-tower"));
        let dense = TextFacts {
            writes_rows: false,
            ..text()
        };
        assert_eq!(refusal(dense, tower()), Some("text-without-images"));
        let no_pad = TextFacts {
            image_token: None,
            ..text()
        };
        assert_eq!(refusal(no_pad, tower()), Some("text-without-images"));
        // an in-process tensor group with the tower on rank zero's card is admitted
        let pair = TextFacts {
            placement: TextPlacement::TensorGroup {
                tower_on_rank_zero: true,
            },
            ..text()
        };
        assert_eq!(refusal(pair, tower()), None);
        // and refused with the tower on another card, as a pipeline span and a member are
        let group = TextFacts {
            placement: TextPlacement::TensorGroup {
                tower_on_rank_zero: false,
            },
            ..text()
        };
        assert_eq!(refusal(group, tower()), Some("tower-on-a-group"));
        for placement in [TextPlacement::PipelineSpan, TextPlacement::Member] {
            let spanned = TextFacts {
                placement,
                ..text()
            };
            assert_eq!(refusal(spanned, tower()), Some("tower-on-a-group"));
            assert_eq!(
                admit_attachment(&spanned, &tower()),
                Err(AttachRefusal::OnAGroup(placement))
            );
        }
        let narrow = TowerFacts {
            row_width: 4096,
            ..tower()
        };
        assert_eq!(refusal(text(), narrow), Some("tower-mismatch"));
        let few = TowerFacts {
            seats: 1,
            ..tower()
        };
        assert_eq!(refusal(text(), few), Some("tower-seats"));
        assert_eq!(
            refusal(
                TextFacts {
                    holds_positions: true,
                    ..text()
                },
                tower()
            ),
            Some("attach-busy")
        );
        for busy in [
            TowerFacts {
                holds_rows: true,
                ..tower()
            },
            TowerFacts {
                lent_elsewhere: true,
                ..tower()
            },
        ] {
            assert_eq!(refusal(text(), busy), Some("attach-busy"));
        }
        // the earlier rule answers when two are broken
        assert_eq!(refusal(no_pad, not_a_tower), Some("tower-not-a-tower"));
        assert_eq!(refusal(group, narrow), Some("tower-on-a-group"));
        // a group's pairing is checked by the later rules as one card's is
        assert_eq!(refusal(pair, narrow), Some("tower-mismatch"));
        assert_eq!(
            refusal(
                TextFacts {
                    holds_positions: true,
                    ..pair
                },
                tower()
            ),
            Some("attach-busy")
        );
        assert_eq!(
            refusal(
                text(),
                TowerFacts {
                    seats: 1,
                    row_width: 1,
                    ..tower()
                }
            ),
            Some("tower-mismatch")
        );
        // the same pairing again: answered while no seat holds positions, refused while one does
        let standing = TextFacts {
            attached_to_this_tower: true,
            ..text()
        };
        assert_eq!(refusal(standing, tower()), None);
        let standing_busy = TextFacts {
            attached_to_this_tower: true,
            holds_positions: true,
            ..text()
        };
        assert_eq!(refusal(standing_busy, tower()), Some("attach-busy"));
        assert_eq!(admit_detach(false, true), Ok(()));
        assert_eq!(admit_detach(true, false), Ok(()));
        assert_eq!(admit_detach(true, true), Err(AttachRefusal::Busy));
        assert!(AttachRefusal::Busy.to_string().starts_with("attach-busy"));
    }

    /// **A text model's placement from its load**: a member whatever else holds, then an in-process
    /// group (the tower on rank zero's card or not), then a pipeline span, else one card; and each
    /// refused placement names itself in the refusal's text.
    ///
    /// **Mutation.** Read a member's `tensor` flag before its membership, compare the tower with a
    /// rank other than zero, or call a group a pipeline span: this fails.
    #[test]
    fn a_text_models_placement_is_read_from_its_load() {
        assert_eq!(
            TextPlacement::of(false, false, 0, 7, 9),
            TextPlacement::OneCard
        );
        assert_eq!(
            TextPlacement::of(false, true, 1, 7, 7),
            TextPlacement::TensorGroup {
                tower_on_rank_zero: true
            }
        );
        assert_eq!(
            TextPlacement::of(false, true, 3, 7, 9),
            TextPlacement::TensorGroup {
                tower_on_rank_zero: false
            }
        );
        assert_eq!(
            TextPlacement::of(false, false, 1, 7, 7),
            TextPlacement::PipelineSpan
        );
        assert_eq!(
            TextPlacement::of(true, true, 1, 7, 7),
            TextPlacement::Member
        );
        assert_eq!(
            TextPlacement::of(true, false, 0, 7, 7),
            TextPlacement::Member
        );
        let text = |placement| AttachRefusal::OnAGroup(placement).to_string();
        assert!(
            text(TextPlacement::TensorGroup {
                tower_on_rank_zero: false
            })
            .contains("rank zero's card")
        );
        assert!(text(TextPlacement::PipelineSpan).contains("layer range"));
        assert!(text(TextPlacement::Member).contains("across processes"));
    }

    /// The image pad is the Qwen 3.5 family's alone.
    #[test]
    fn only_the_qwen35_family_takes_image_rows() {
        assert_eq!(image_embedding_token("qwen35"), Some(248_056));
        assert_eq!(image_embedding_token("nemochonk"), Some(10));
        assert_eq!(image_embedding_token("qwen3"), None);
        assert_eq!(image_embedding_token("llama"), None);
        assert_eq!(WindowGrid::of_patches(8, 6), WindowGrid { nx: 4, ny: 3 });
        assert_eq!(WindowGrid::of_patches(8, 6).rows(), 12);
    }

    /// **The widening is exact for every half value**: the same `f32` the tower's reference
    /// conversion answers, NaN staying a NaN.
    #[test]
    fn every_half_widens_exactly() {
        for bits in 0..=u16::MAX {
            let ours = half_to_f32(bits);
            let reference = crate::kernels::whisper_runner::half_value(bits);
            if reference.is_nan() {
                assert!(ours.is_nan(), "{bits:#06x}");
            } else {
                assert_eq!(ours.to_bits(), reference.to_bits(), "{bits:#06x}");
            }
        }
    }
}
