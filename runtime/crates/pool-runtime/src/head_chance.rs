// =============================================================================
// File: head_chance.rs
// Description: Where a draft of a model's own prediction head ends because the head is unsure: what its softmax over the
//              candidates is worth, the chance that a draft holds so far, and the least chance that pays. One definition for
//              every backend.
// Example: let mut chance = DraftChance::default(); let step = chance.takes(0.93); assert!(step.verified && step.goes_on);
// =============================================================================

//! A token of a draft pays only where the target is likely to pick it: it costs a pass of the head and a row of the verify.
//! The head says how sure it is, by the share of its best candidate in the softmax over the candidates that the coarse copy
//! names (`tenta_quant::coarse_rows`). That tells a token that holds from one that does not as well as the softmax over the
//! whole vocabulary does (0.907 against 0.908, one is perfect), and it is too sure by about the same amount in every kind
//! of text, so one table corrects it ([`holds`]; 39,621 tokens of code, tools, maths, reasoning, prose and Polish).
//!
//! **The rule.** The chance that a draft holds up to a token is the product of the corrected shares up to it. A draft ends
//! where that chance, times what a next token holds on average, is under [`LEAST_CHANCE`], and a last token whose own chance is
//! under it is not verified. So a draft may end up empty. One least chance serves one client and thirty-two, on every machine
//! (`evidence/TF-P02-142/nano-certainty-and-copy-20261225.md`).
//!
//! **A seat that writes alone may verify a token at a lower chance than another pass is made at** ([`DraftChance::among`]): the
//! head's pass is paid, the token costs a row of the verify alone, and no other client waits for that row. What a row costs
//! beside a round is the device's, so the chance is a row of one table, by target ([`LONE_CHANCES`]).
//!
//! **It draws nothing of a text.** Whether a token is proposed follows from the seat's own rows and the draft before it, never
//! from the target's draw behind them. So a token is accepted or drawn with the target's own distribution whether it was
//! proposed or not, and at temperature zero the text is the one without drafts.

/// The least chance that a draft's next token pays at.
pub const LEAST_CHANCE: f32 = 0.3;
/// **The least chance at which a token that is drafted is verified where its seat writes alone, by target**: what one more row of
/// a verify takes, over what a lone client's token takes. A target without a row here verifies from [`LEAST_CHANCE`] on.
///
/// Two R9700s (gfx1201): a further row takes 0.3 to 0.5 ms, a token 4.4 ms at T = 0 and 4.9 at 0.7
/// (`evidence/TF-P02-142/amd-lone-client-20261228.md`). Four RTX 3090s (sm_86) need no row: a further one takes 1.0 to 1.3 ms, a
/// token 3.4 ms, which gives [`LEAST_CHANCE`] itself.
pub const LONE_CHANCES: [(&str, f32); 1] = [("gfx1201", 0.1)];
/// What a next token holds on average where all before it held.
pub const NEXT_HOLDS: f32 = 0.78;
/// How often a token holds by the head's own share for it.
pub const HOLDS: [(f32, f32); 15] = [
    (0., 0.),
    (0.075, 0.05),
    (0.154, 0.113),
    (0.252, 0.147),
    (0.351, 0.257),
    (0.451, 0.32),
    (0.549, 0.392),
    (0.65, 0.479),
    (0.75, 0.578),
    (0.853, 0.654),
    (0.927, 0.752),
    (0.967, 0.834),
    (0.989, 0.892),
    (0.999, 0.984),
    (1., 0.99),
];

/// **How often a token holds that the head gives this share**, between two measured shares on the line between them. A share that
/// is no number holds never.
#[must_use]
pub fn holds(share: f32) -> f32 {
    let mut before = HOLDS[0];
    for own in HOLDS {
        if share <= own.0 {
            let width = own.0 - before.0;
            let along = if width > 0. {
                (share - before.0).max(0.) / width
            } else {
                0.
            };
            return before.1 + along * (own.1 - before.1);
        }
        before = own;
    }
    if share.is_nan() { 0. } else { before.1 }
}

/// What becomes of a draft behind one more token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftStep {
    /// The token goes to the verify.
    pub verified: bool,
    /// Another token is worth a pass.
    pub goes_on: bool,
}

/// **The chance that a draft holds so far**, and the least one its tokens are verified at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftChance {
    holds: f32,
    verified: f32,
}

impl Default for DraftChance {
    fn default() -> Self {
        Self {
            holds: 1.,
            verified: LEAST_CHANCE,
        }
    }
}

impl DraftChance {
    /// A draft beside `writers` writing seats, its own among them, on a device of `target`. A seat that drafts nothing counts too:
    /// it waits for every row of the verify. So the backend names the larger of two numbers, the seats that draft in this call and
    /// those of its last step or verify.
    #[must_use]
    pub fn among(target: &str, writers: usize) -> Self {
        let own = LONE_CHANCES.iter().find(|row| row.0 == target);
        match own {
            Some(&(_, verified)) if writers == 1 => Self {
                verified,
                ..Self::default()
            },
            _ => Self::default(),
        }
    }

    /// The draft's next token, which the head gives `share` of its candidates' softmax.
    pub fn takes(&mut self, share: f32) -> DraftStep {
        self.holds *= holds(share);
        DraftStep {
            verified: self.holds >= self.verified,
            goes_on: self.holds * NEXT_HOLDS >= LEAST_CHANCE,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The correction rises with the share, never above what the head says of itself where it is unsure, and answers the measured
    /// points themselves.
    #[test]
    fn a_surer_head_holds_more() {
        for (share, own) in HOLDS {
            assert!((holds(share) - own).abs() < 1e-6, "{share}");
        }
        let steps = (0..=1000_u16).map(|at| holds(f32::from(at) / 1000.));
        let steps = steps.collect::<Vec<_>>();
        assert!(steps.is_sorted());
        assert_eq!(holds(f32::NAN), 0.);
        assert_eq!((holds(-1.), holds(2.)), (0., 0.99));
    }

    fn walked(mut chance: DraftChance, shares: &[f32]) -> Vec<(bool, bool)> {
        let steps = shares.iter().map(|share| chance.takes(*share));
        steps.map(|own| (own.verified, own.goes_on)).collect()
    }

    /// **A seat that writes alone verifies a token that is there, and goes on no further than any other.** A token that hardly
    /// ever holds costs its row for nothing and stays out here too.
    ///
    /// **Mutation:** let the lone seat's least chance decide the next pass too: the draft at 0.3 goes on.
    #[test]
    fn a_lone_draft_verifies_what_is_drafted() {
        let shares = [&[0.3][..], &[0.5], &[0.93, 0.75, 0.75], &[0.1], &[f32::NAN]];
        let alone = shares.map(|own| walked(DraftChance::among("gfx1201", 1), own));
        assert_eq!(
            alone,
            [
                vec![(true, false)],
                vec![(true, false)],
                vec![(true, true), (true, true), (true, false)],
                vec![(false, false)],
                vec![(false, false)],
            ]
        );
        for (own, alone) in shares.iter().zip(&alone) {
            let beside = walked(DraftChance::default(), own);
            let on = |steps: &[(bool, bool)]| steps.iter().map(|own| own.1).collect::<Vec<_>>();
            assert_eq!(on(&beside), on(alone));
        }
        // Beside another seat, and on a target nobody has measured, the rule is every seat's.
        assert_eq!(DraftChance::among("gfx1201", 2), DraftChance::default());
        assert_eq!(DraftChance::among("unknown", 1), DraftChance::default());
        assert!(
            LONE_CHANCES
                .iter()
                .all(|row| row.1 > 0. && row.1 <= LEAST_CHANCE)
        );
    }

    /// **A draft goes on while the next token is likely to hold.** A token the head is unsure of is not verified, one it is just
    /// sure enough of is the last, and a sure head drafts to the length it was asked for.
    ///
    /// **Mutation:** leave the average of the next token out: the draft at 0.55 goes on.
    #[test]
    fn a_draft_ends_where_its_next_token_would_not_pay() {
        let walk = |shares: &[f32]| walked(DraftChance::default(), shares);
        assert_eq!(walk(&[0.3]), [(false, false)]);
        assert_eq!(walk(&[0.5]), [(true, false)]);
        assert_eq!(walk(&[0.55]), [(true, true)]);
        assert_eq!(walk(&[0.99; 5]), [(true, true); 5]);
        assert_eq!(
            walk(&[0.93, 0.75, 0.75]),
            [(true, true), (true, true), (false, false)]
        );
        assert_eq!(walk(&[f32::NAN]), [(false, false)]);
    }
}
