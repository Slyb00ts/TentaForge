// =============================================================================
// File: lone.rs
// Description: The packets by which a card decides for one NemoChonk row what the host decides for a prompt block: its experts, the exponents of its decays, and the cache row of its position.
// Example: card.script.stage([LoneRoute { scores, lists, .. }.packet()?]);
// =============================================================================

//! The bits are the host's own (`tenta_schedule::nemochonk::expert_route`, [`super::host::Decays`],
//! [`super::host::IndexNorm`]). `lone_device_tests` holds each program to them.

use super::plan::{DECAYS, HEAD_UNIT};
use super::refused;
use crate::kernels::program::{Dispatch, Program};
use std::io;
use tenta_execution_artifact::NEMOCHONK_EXPERT_SCALE;

fn packet(program: Program, workgroups: usize, arguments: Vec<(usize, u64)>) -> Dispatch {
    Dispatch {
        program,
        barrier: true,
        workgroups: workgroups as u32,
        arguments,
    }
}

/// The ten experts of a row, their weights in the order they were picked, and where each card finds their matrices.
#[derive(Clone, Copy, Debug)]
pub(super) struct LoneRoute {
    /// 512 scores of the router, and the corrections of the layer.
    pub(super) scores: u64,
    pub(super) corrections: u64,
    /// The layer's experts: on each card of a pair the address of an up and of a down projection, or zeros.
    pub(super) places: u64,
    /// Each card's list of ten ups and ten downs, of which this writes the matrices and leaves the inputs. A gate whose
    /// expert the card does not have gets none. Zero for a card that is not there.
    pub(super) lists: [u64; 2],
    pub(super) weights: u64,
    pub(super) fault: u64,
    pub(super) powers: u64,
}

impl LoneRoute {
    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        let [near, far] = self.lists;
        if near == 0 || self.places == 0 {
            return Err(refused("a route without its tables"));
        }
        Ok(packet(
            Program::NanoLoneRoute,
            1,
            vec![
                (0x00, self.scores),
                (0x08, self.corrections),
                (0x10, self.places),
                (0x18, near),
                (0x20, far),
                (0x28, self.weights),
                (0x30, self.fault),
                (0x38, self.powers),
                (0x40, u64::from(NEMOCHONK_EXPERT_SCALE.to_bits())),
            ],
        ))
    }
}

/// The exponents of a card's heads for one row.
#[derive(Clone, Copy, Debug)]
pub(super) struct LoneRates {
    pub(super) row: u64,
    /// The weights, the biases and the decays of the heads.
    pub(super) weights: u64,
    pub(super) bias: u64,
    pub(super) decay: u64,
    pub(super) to: u64,
    pub(super) heads: usize,
}

impl LoneRates {
    pub(super) fn packet(&self) -> io::Result<Dispatch> {
        if !(1..=DECAYS).contains(&self.heads) || !self.heads.is_multiple_of(HEAD_UNIT) {
            return Err(refused("the exponents of no whole units of heads"));
        }
        Ok(packet(
            Program::NanoLoneRates,
            self.heads / HEAD_UNIT,
            vec![
                (0x00, self.row),
                (0x08, self.weights),
                (0x10, self.bias),
                (0x18, self.decay),
                (0x20, self.to),
            ],
        ))
    }
}

/// The codes of a position: its key, its value and its normalized index row.
#[derive(Clone, Copy, Debug)]
pub(super) struct LoneStore {
    pub(super) rows: [u64; 3],
    /// The gain and the bias of the norm of an index row.
    pub(super) norm: [u64; 2],
    pub(super) fault: u64,
}

impl LoneStore {
    /// Where the packet names the places of the three.
    const PLACES: [usize; 3] = [0x28, 0x30, 0x38];

    /// The packet that stores them at `to`.
    pub(super) fn packet(&self, to: [u64; 3]) -> io::Result<Dispatch> {
        let from = (0..).step_by(8).zip(self.rows.into_iter().chain(self.norm));
        let arguments = from.chain(Self::PLACES.into_iter().zip(to));
        let mut arguments = arguments.collect::<Vec<_>>();
        arguments.push((0x40, self.fault));
        Ok(packet(Program::NanoLoneStore, 1, arguments))
    }
    /// Gives a packet other places.
    pub(super) fn redirect(packet: &mut Dispatch, to: [u64; 3]) -> io::Result<()> {
        let stores = matches!(packet.program, Program::NanoLoneStore);
        for (place, to) in Self::PLACES.into_iter().zip(to) {
            let mut arguments = packet.arguments.iter_mut();
            let argument = arguments.find(|(offset, _)| stores && *offset == place);
            argument
                .ok_or_else(|| refused("a packet that stores no position"))?
                .1 = to;
        }
        Ok(())
    }
}
