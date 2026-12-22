// SPDX-License-Identifier: Apache-2.0
//! Sudoku puzzles in the spirit of Sudoku-Extreme (HRM, arXiv:2506.21734):
//! a unique solution that singles alone do not reach, so a solver has to
//! search. The construction is this generator's own:
//! 1. a complete grid filled by backtracking in random digit order;
//! 2. clues removed in random order while the solution stays unique;
//! 3. the puzzle kept only if a complete search with propagation of naked
//!    and hidden singles needs at least a given number of guesses.
//!
//! Grids are 81 characters, row by row, `.` for an empty cell.

use serde::{Deserialize, Serialize};

use crate::support::rng::Rng;

/// The least number of guesses a kept puzzle needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SudokuConfig {
    pub min_guesses: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sudoku {
    pub puzzle: String,
    pub solution: String,
    pub clues: usize,
    pub guesses: usize,
}

/// The 27 units (rows, columns, boxes) as cell indices.
fn units() -> Vec<[usize; 9]> {
    let rows = (0..9).map(|r| std::array::from_fn(|k| r * 9 + k));
    let cols = (0..9).map(|c| std::array::from_fn(|k| k * 9 + c));
    let boxes = (0..9).map(|b| std::array::from_fn(|k| (b / 3 * 3 + k / 3) * 9 + b % 3 * 3 + k % 3));
    rows.chain(cols).chain(boxes).collect()
}

/// The digits cell `i` may take, as bits 1..=9.
fn candidates(cells: &[u8; 81], i: usize) -> u16 {
    let (r, c) = (i / 9, i % 9);
    let mut used = 0u16;
    for k in 0..9 {
        used |= 1 << cells[r * 9 + k] | 1 << cells[k * 9 + c] | 1 << cells[(r / 3 * 3 + k / 3) * 9 + c / 3 * 3 + k % 3];
    }
    !used & 0x3fe
}

/// Naked and hidden singles until none applies; false on a contradiction.
fn propagate(cells: &mut [u8; 81], units: &[[usize; 9]]) -> bool {
    loop {
        let mut progress = false;
        for i in 0..81 {
            if cells[i] != 0 {
                continue;
            }
            match candidates(cells, i) {
                0 => return false,
                m if m.is_power_of_two() => (cells[i], progress) = (m.trailing_zeros() as u8, true),
                _ => {}
            }
        }
        for unit in units {
            for d in 1..=9u8 {
                if unit.iter().any(|&i| cells[i] == d) {
                    continue;
                }
                let mut places = unit.iter().filter(|&&i| cells[i] == 0 && candidates(cells, i) >> d & 1 == 1);
                match (places.next(), places.next()) {
                    (None, _) => return false,
                    (Some(&i), None) => (cells[i], progress) = (d, true),
                    _ => {}
                }
            }
        }
        if !progress {
            return true;
        }
    }
}

/// Solutions of `cells` up to `limit`, the first left in `first`, counting
/// every guess at a cell of two or more candidates; digits are tried in
/// ascending order, or in random order with `rng`.
fn search(cells: [u8; 81], units: &[[usize; 9]], limit: usize, first: &mut Option<[u8; 81]>, guesses: &mut usize, rng: &mut Option<&mut Rng>) -> usize {
    let mut cells = cells;
    if !propagate(&mut cells, units) {
        return 0;
    }
    let Some(i) = (0..81).filter(|&i| cells[i] == 0).min_by_key(|&i| candidates(&cells, i).count_ones()) else {
        first.get_or_insert(cells);
        return 1;
    };
    let m = candidates(&cells, i);
    let mut digits: Vec<u8> = (1..=9).filter(|d| m >> d & 1 == 1).collect();
    if let Some(r) = rng.as_deref_mut() {
        r.shuffle(&mut digits);
    }
    let mut found = 0;
    for d in digits {
        *guesses += usize::from(m.count_ones() > 1);
        cells[i] = d;
        found += search(cells, units, limit - found, first, guesses, rng);
        if found >= limit {
            break;
        }
    }
    found
}

fn text(cells: &[u8; 81]) -> String {
    cells.iter().map(|&d| if d == 0 { '.' } else { char::from(b'0' + d) }).collect()
}

pub fn sudoku(rng: &mut Rng, c: SudokuConfig) -> Sudoku {
    let units = units();
    loop {
        let (mut full, mut guesses) = (None, 0);
        search([0; 81], &units, 1, &mut full, &mut guesses, &mut Some(&mut *rng));
        let full = full.expect("the empty grid has a solution");
        let mut puzzle = full;
        let mut order: Vec<usize> = (0..81).collect();
        rng.shuffle(&mut order);
        for i in order {
            let keep = puzzle[i];
            puzzle[i] = 0;
            if search(puzzle, &units, 2, &mut None, &mut 0, &mut None) != 1 {
                puzzle[i] = keep;
            }
        }
        let mut guesses = 0;
        search(puzzle, &units, 2, &mut None, &mut guesses, &mut None);
        if guesses >= c.min_guesses {
            let clues = puzzle.iter().filter(|&&d| d != 0).count();
            return Sudoku { puzzle: text(&puzzle), solution: text(&full), clues, guesses };
        }
    }
}
