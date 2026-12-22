// SPDX-License-Identifier: Apache-2.0
//! The puzzles against checks written apart from the generators: a maze's
//! marked path walked and its shortest paths counted, and a Sudoku's
//! solution validated, its uniqueness counted by plain backtracking, and
//! singles shown not to finish it.

use std::collections::VecDeque;

use super::*;
use crate::support::rng::Rng;

fn cells(s: &str) -> (usize, Vec<u8>) {
    let rows: Vec<&str> = s.lines().collect();
    (rows.len(), rows.concat().into_bytes())
}

fn adjacent(n: usize, i: usize) -> Vec<usize> {
    let (r, c) = (i / n, i % n);
    let mut out = Vec::new();
    if r > 0 { out.push(i - n); }
    if r + 1 < n { out.push(i + n); }
    if c > 0 { out.push(i - 1); }
    if c + 1 < n { out.push(i + 1); }
    out
}

/// Distances from `from` over cells that are not walls, and the exact
/// number of shortest paths to each.
fn layers(grid: &[u8], n: usize, from: usize) -> (Vec<usize>, Vec<u64>) {
    let (mut dist, mut count) = (vec![usize::MAX; grid.len()], vec![0u64; grid.len()]);
    (dist[from], count[from]) = (0, 1);
    let mut queue = VecDeque::from([from]);
    while let Some(i) = queue.pop_front() {
        for j in adjacent(n, i).into_iter().filter(|&j| grid[j] != WALL) {
            if dist[j] == usize::MAX {
                dist[j] = dist[i] + 1;
                queue.push_back(j);
            }
            if dist[j] == dist[i] + 1 {
                count[j] += count[i];
            }
        }
    }
    (dist, count)
}

#[test]
fn maze_paths_are_long_unique_and_marked() {
    let mut rng = Rng::new(3);
    for _ in 0..10 {
        let m = maze(&mut rng, MazeConfig { size: 30, loops: 0.05, min_path: 110 });
        let ((n, grid), (_, answer)) = (cells(&m.grid), cells(&m.answer));
        assert_eq!((n, grid.len(), answer.len()), (30, 900, 900));
        let find = |b: u8| -> usize {
            let at: Vec<usize> = (0..900).filter(|&i| grid[i] == b).collect();
            assert_eq!(at.len(), 1);
            at[0]
        };
        let (s, g) = (find(START), find(GOAL));
        assert!((0..900).all(|i| grid[i] == answer[i] || (grid[i] == OPEN && answer[i] == PATH)), "the answer only marks open cells");
        let (dist, count) = layers(&grid, n, s);
        assert!(m.moves >= 110);
        assert_eq!((dist[g], count[g]), (m.moves, 1), "one shortest path of the stated length");
        let (mut at, mut prev, mut steps) = (s, usize::MAX, 0);
        while at != g {
            let next: Vec<usize> = adjacent(n, at).into_iter().filter(|&j| j != prev && (answer[j] == PATH || answer[j] == GOAL)).collect();
            assert_eq!(next.len(), 1, "the marked cells form one path");
            (prev, at, steps) = (at, next[0], steps + 1);
        }
        assert_eq!(steps, m.moves);
        assert_eq!(answer.iter().filter(|&&b| b == PATH).count(), m.moves - 1);
    }
}

fn digits(s: &str) -> Vec<u8> {
    s.bytes().map(|b| if b == b'.' { 0 } else { b - b'0' }).collect()
}

fn legal(grid: &[u8], i: usize, d: u8) -> bool {
    let (r, c) = (i / 9, i % 9);
    (0..9).all(|k| grid[r * 9 + k] != d && grid[k * 9 + c] != d && grid[(r / 3 * 3 + k / 3) * 9 + c / 3 * 3 + k % 3] != d)
}

/// Solutions up to `limit` by backtracking on the empty cell with the
/// fewest legal digits.
fn count(grid: &mut [u8], limit: usize) -> usize {
    let Some(i) = (0..81).filter(|&i| grid[i] == 0).min_by_key(|&i| (1..=9).filter(|&d| legal(grid, i, d)).count()) else { return 1 };
    let mut found = 0;
    for d in 1..=9 {
        if found < limit && legal(grid, i, d) {
            grid[i] = d;
            found += count(grid, limit - found);
            grid[i] = 0;
        }
    }
    found
}

/// Fills naked singles (one legal digit) and hidden singles (one place in a
/// row, column or box) until neither applies.
fn singles(grid: &mut [u8]) {
    let unit = |u: usize, k: usize| match u / 9 {
        0 => u % 9 * 9 + k,
        1 => k * 9 + u % 9,
        _ => (u % 9 / 3 * 3 + k / 3) * 9 + u % 3 * 3 + k % 3,
    };
    let mut progress = true;
    while progress {
        progress = false;
        for i in 0..81 {
            let legal_digits: Vec<u8> = (1..=9).filter(|&d| grid[i] == 0 && legal(grid, i, d)).collect();
            if legal_digits.len() == 1 {
                (grid[i], progress) = (legal_digits[0], true);
            }
        }
        for u in 0..27 {
            for d in 1..=9 {
                let places: Vec<usize> = (0..9).map(|k| unit(u, k)).filter(|&i| grid[i] == 0 && legal(grid, i, d)).collect();
                if places.len() == 1 && (0..9).all(|k| grid[unit(u, k)] != d) {
                    (grid[places[0]], progress) = (d, true);
                }
            }
        }
    }
}

#[test]
fn sudoku_puzzles_are_unique_and_need_search() {
    let mut rng = Rng::new(5);
    for _ in 0..5 {
        let s = sudoku(&mut rng, SudokuConfig { min_guesses: 2 });
        let (puzzle, solution) = (digits(&s.puzzle), digits(&s.solution));
        assert_eq!((puzzle.len(), solution.len()), (81, 81));
        assert!((0..81).all(|i| puzzle[i] == 0 || puzzle[i] == solution[i]), "the clues agree with the solution");
        assert!((0..81).all(|i| { let mut g = solution.clone(); let d = g[i]; g[i] = 0; legal(&g, i, d) }), "the solution is a Sudoku");
        assert_eq!(s.clues, puzzle.iter().filter(|&&d| d != 0).count());
        assert_eq!(count(&mut puzzle.clone(), 2), 1, "the solution is unique");
        let mut partial = puzzle.clone();
        singles(&mut partial);
        assert!(partial.contains(&0), "singles alone do not finish the puzzle");
        assert!(s.guesses >= 2);
    }
}
