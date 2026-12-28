// =============================================================================
// File: nano_drafts/runs.rs
// Description: The free places for readouts as runs of neighbours, so that a chunk's rows leave theirs in few copies however long a server has run.
// Example: let mut free = FreeRuns::new(1024); let places = free.take(8); free.give(places[0]);
// =============================================================================

use std::collections::BTreeMap;

/// Numbers that nobody has, by the first of each run of neighbours. No two runs touch.
#[derive(Default)]
pub(super) struct FreeRuns {
    runs: BTreeMap<u32, u32>,
    count: usize,
}

impl FreeRuns {
    pub fn new(count: usize) -> Self {
        let whole = u32::try_from(count).ok().filter(|&count| count > 0);
        Self {
            runs: whole.map(|count| (0, count)).into_iter().collect(),
            count: whole.map_or(0, |_| count),
        }
    }

    pub const fn len(&self) -> usize {
        self.count
    }

    /// So many numbers in their order, fewer where fewer are left. They are of the shortest run that has them all, so that the long
    /// ones stay for long asks, and otherwise of as few runs as there are.
    pub fn take(&mut self, count: usize) -> Vec<u32> {
        let mut left = u32::try_from(count.min(self.count)).unwrap_or(u32::MAX);
        let mut taken = Vec::with_capacity(left as usize);
        while left > 0 {
            let runs = self.runs.iter().map(|(&first, &length)| (first, length));
            let whole = runs.clone().filter(|&(_, length)| length >= left);
            let run = whole.min_by_key(|&(first, length)| (length, first));
            let longest = || runs.max_by_key(|&(first, length)| (length, u32::MAX - first));
            let Some((first, length)) = run.or_else(longest) else {
                break;
            };
            let own = length.min(left);
            self.runs.remove(&first);
            if own < length {
                self.runs.insert(first + own, length - own);
            }
            taken.extend(first..first + own);
            left -= own;
        }
        self.count -= taken.len();
        taken.sort_unstable();
        taken
    }

    /// Give a number back that [`Self::take`] gave.
    pub fn give(&mut self, number: u32) {
        let (mut first, mut length) = (number, 1);
        let before = self.runs.range(..number).next_back();
        if let Some((&own, &count)) = before.filter(|(own, count)| **own + **count == number) {
            (first, length) = (own, count + 1);
        }
        if let Some(behind) = self.runs.remove(&(number + 1)) {
            length += behind;
        }
        self.runs.insert(first, length);
        self.count += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::FreeRuns;

    fn stretches(numbers: &[u32]) -> usize {
        numbers.chunk_by(|a, b| a + 1 == *b).count()
    }

    /// **Mutation caught:** a list that hands out what came back last: after some rounds a chunk's rows lie in as many pieces as it has
    /// rows, and a prompt pass waits for a copy of each.
    #[test]
    fn a_chunk_has_its_places_together_behind_many_small_asks() {
        let mut free = FreeRuns::new(8 * 1024);
        let mut small: Vec<Vec<u32>> = Vec::new();
        let mut state = 7_u32;
        for turn in 0..400 {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            small.push(free.take(1 + (state >> 16) as usize % 5));
            if turn >= 64 {
                let own = small.swap_remove((state >> 8) as usize % small.len());
                own.into_iter().rev().for_each(|number| free.give(number));
            }
            if turn % 16 == 0 {
                let chunks: Vec<_> = (0..4).map(|_| free.take(1024)).collect();
                for chunk in &chunks {
                    assert_eq!((chunk.len(), stretches(chunk)), (1024, 1), "turn {turn}");
                }
                // they come back row by row in another order
                for number in (0..1024).flat_map(|row| chunks.iter().map(move |own| own[row])) {
                    free.give(number);
                }
            }
        }
        small
            .into_iter()
            .flatten()
            .for_each(|number| free.give(number));
        assert_eq!((free.len(), free.runs.len()), (8 * 1024, 1));
    }

    /// Every number has one owner, an ask past what is left gets the rest, and one that no run holds gets the fewest pieces.
    #[test]
    fn an_ask_past_every_run_takes_the_longest_first() {
        let mut free = FreeRuns::new(10);
        let all = free.take(10);
        assert_eq!(all, (0..10).collect::<Vec<_>>());
        assert!(free.take(1).is_empty());
        for number in [0, 1, 2, 4, 6, 7, 8, 9] {
            free.give(number);
        }
        assert_eq!(free.take(1), [4]);
        assert_eq!(free.take(5), [0, 6, 7, 8, 9]);
        assert_eq!(free.take(9), [1, 2]);
        assert_eq!(free.len(), 0);
    }
}
