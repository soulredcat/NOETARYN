// SPDX-License-Identifier: Apache-2.0
//! Puzzles of the working-state gate (docs/research/WORKING-STATE.md) that
//! need search over many steps: mazes with a long, unique shortest path and
//! Sudoku puzzles that singles alone do not solve. Each answer is checked
//! by construction: a breadth-first search and a complete solver.

mod maze;
mod sudoku;
#[cfg(test)]
mod tests;

pub use maze::*;
pub use sudoku::*;
