//! A flat table over terrain quadrants, for maps that hold most quadrants of a worldspace.

use bevy::{math::IVec2, platform::collections::HashMap};
use shared::lod::LodTier;

/// Cells this far from the origin on either axis live in the flat table; the rest in a map.
const DENSE_LIMIT: i32 = 1024;
/// Spare cells added on each side when the table grows, so a scan of a worldspace grows it rarely.
const GROWTH: i32 = 32;

/// One nonzero byte per (cell, quadrant). Zero means absent.
#[derive(Default, Clone)]
pub(super) struct QuadrantGrid {
    min: IVec2,
    size: IVec2,
    cells: Vec<[u8; 4]>,
    far: HashMap<IVec2, [u8; 4]>,
}

impl QuadrantGrid {
    fn index(&self, cell: IVec2) -> Option<usize> {
        let at = cell.checked_sub(self.min)?;
        (at.cmpge(IVec2::ZERO).all() && at.cmplt(self.size).all())
            .then(|| at.y as usize * self.size.x as usize + at.x as usize)
    }

    fn is_dense(cell: IVec2) -> bool {
        (-DENSE_LIMIT..=DENSE_LIMIT).contains(&cell.x)
            && (-DENSE_LIMIT..=DENSE_LIMIT).contains(&cell.y)
    }

    /// The four quadrants of a cell.
    pub(super) fn cell(&self, cell: IVec2) -> [u8; 4] {
        match self.index(cell) {
            Some(index) => self.cells[index],
            None if self.far.is_empty() => [0; 4],
            None => self.far.get(&cell).copied().unwrap_or_default(),
        }
    }

    pub(super) fn get(&self, (cell, quadrant): (IVec2, u8)) -> u8 {
        self.cell(cell)
            .get(usize::from(quadrant))
            .copied()
            .unwrap_or(0)
    }

    pub(super) fn get_mut(&mut self, (cell, quadrant): (IVec2, u8)) -> &mut u8 {
        &mut self.cell_mut(cell)[usize::from(quadrant & 3)]
    }

    fn cell_mut(&mut self, cell: IVec2) -> &mut [u8; 4] {
        if !Self::is_dense(cell) {
            return self.far.entry(cell).or_default();
        }
        let index = match self.index(cell) {
            Some(index) => index,
            None => {
                self.grow(cell);
                let at = cell - self.min;
                at.y as usize * self.size.x as usize + at.x as usize
            }
        };
        &mut self.cells[index]
    }

    fn grow(&mut self, cell: IVec2) {
        let (low, high) = if self.cells.is_empty() {
            (cell, cell + IVec2::ONE)
        } else {
            (self.min, self.min + self.size)
        };
        // Only a side that has to move takes the spare cells.
        let min = IVec2::select(cell.cmplt(low), cell - GROWTH, low);
        let max = IVec2::select(cell.cmpge(high), cell + 1 + GROWTH, high);
        let size = max - min;
        let mut cells = vec![[0; 4]; size.x as usize * size.y as usize];
        for y in 0..self.size.y {
            let from = y as usize * self.size.x as usize;
            let to =
                (y + self.min.y - min.y) as usize * size.x as usize + (self.min.x - min.x) as usize;
            let width = self.size.x as usize;
            cells[to..to + width].copy_from_slice(&self.cells[from..from + width]);
        }
        (self.min, self.size, self.cells) = (min, size, cells);
    }

    /// Empties the table and keeps its allocation.
    pub(super) fn clear(&mut self) {
        self.cells.fill([0; 4]);
        self.far.clear();
    }

    /// The cells that hold any quadrant.
    pub(super) fn occupied(&self) -> impl Iterator<Item = (IVec2, [u8; 4])> + '_ {
        let width = self.size.x.max(1) as usize;
        self.cells
            .iter()
            .enumerate()
            .filter(|(_, cell)| **cell != [0; 4])
            .map(move |(index, cell)| {
                let at = IVec2::new((index % width) as i32, (index / width) as i32);
                (self.min + at, *cell)
            })
            .chain(self.far.iter().map(|(cell, value)| (*cell, *value)))
    }
}

/// The selection of one refresh by quadrant (cell, quadrant index).
#[derive(Default, Clone)]
pub(super) struct AppliedSelection(QuadrantGrid);

/// Recorded as selecting no tier. No tier has this bit.
const SELECTS_NOTHING: u8 = 1;

impl AppliedSelection {
    pub(super) fn get(&self, key: &(IVec2, u8)) -> Option<Option<LodTier>> {
        match self.0.get(*key) {
            0 => None,
            bits => Some(LodTier::ALL.into_iter().find(|tier| *tier as u8 == bits)),
        }
    }

    /// Whether the selection draws `tier` in the quadrant.
    pub(super) fn draws(&self, key: (IVec2, u8), tier: LodTier) -> bool {
        self.0.get(key) == tier as u8
    }

    pub(super) fn insert(&mut self, key: (IVec2, u8), selected: Option<LodTier>) {
        *self.0.get_mut(key) = selected.map_or(SELECTS_NOTHING, |tier| tier as u8);
    }

    /// Records one selection for all four quadrants of `cell`.
    pub(super) fn insert_cell(&mut self, cell: IVec2, selected: Option<LodTier>) {
        *self.0.cell_mut(cell) = [selected.map_or(SELECTS_NOTHING, |tier| tier as u8); 4];
    }

    pub(super) fn clear(&mut self) {
        self.0.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grid_keeps_every_quadrant_as_it_grows_in_any_direction() {
        let mut grid = QuadrantGrid::default();
        let mut expected = std::collections::HashMap::new();
        for (step, cell) in [
            (0, 0),
            (40, -3),
            (-90, 12),
            (5, 200),
            (-7, -150),
            (5000, -9000),
        ]
        .into_iter()
        .enumerate()
        {
            for quadrant in 0..4u8 {
                let key = (IVec2::new(cell.0, cell.1), quadrant);
                let value = (step as u8) * 4 + quadrant + 1;
                *grid.get_mut(key) = value;
                expected.insert(key, value);
            }
        }
        for (key, value) in &expected {
            assert_eq!(grid.get(*key), *value, "{key:?}");
        }
        assert_eq!(grid.occupied().count(), 6);
        assert_eq!(grid.get((IVec2::new(1, 1), 0)), 0);
        grid.clear();
        assert_eq!(grid.occupied().count(), 0);
    }

    #[test]
    fn a_selection_tells_nothing_selected_from_never_selected() {
        let mut applied = AppliedSelection::default();
        applied.insert((IVec2::ZERO, 1), None);
        applied.insert((IVec2::ZERO, 2), Some(LodTier::Tier32));
        assert_eq!(applied.get(&(IVec2::ZERO, 0)), None);
        assert_eq!(applied.get(&(IVec2::ZERO, 1)), Some(None));
        assert_eq!(applied.get(&(IVec2::ZERO, 2)), Some(Some(LodTier::Tier32)));
        assert!(applied.draws((IVec2::ZERO, 2), LodTier::Tier32));
        assert!(!applied.draws((IVec2::ZERO, 1), LodTier::Tier4));
    }
}
