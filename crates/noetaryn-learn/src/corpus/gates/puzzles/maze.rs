// SPDX-License-Identifier: Apache-2.0
//! Mazes in the spirit of Maze-Hard (HRM, arXiv:2506.21734; TRM,
//! arXiv:2510.04871): an n × n grid of walls and open cells with a start
//! and a goal whose shortest path is longer than a bound and unique, and
//! as the answer the grid with that path marked. The construction is this
//! generator's own:
//! 1. a perfect maze carved by a randomized depth-first search over the
//!    cells at odd coordinates;
//! 2. walls between two open cells opened at random, so the maze has loops;
//! 3. a start and a goal drawn until their shortest path is long enough and
//!    the only one of its length.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::support::rng::Rng;

pub const WALL: u8 = b'#';
pub const OPEN: u8 = b'.';
pub const START: u8 = b'S';
pub const GOAL: u8 = b'G';
pub const PATH: u8 = b'o';

/// Side, share of walls between open cells that are opened, and the
/// shortest path's least number of moves.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MazeConfig {
    pub size: usize,
    pub loops: f64,
    pub min_path: usize,
}

/// The grid and the answer as rows joined by newlines, and the moves of
/// the shortest path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Maze {
    pub grid: String,
    pub answer: String,
    pub moves: usize,
}

/// The open neighbours of cell `i` in an n × n grid.
fn neighbours(cells: &[u8], n: usize, i: usize) -> impl Iterator<Item = usize> + '_ {
    let (r, c) = (i / n, i % n);
    [(r > 0).then(|| i - n), (r + 1 < n).then(|| i + n), (c > 0).then(|| i - 1), (c + 1 < n).then(|| i + 1)]
        .into_iter()
        .flatten()
        .filter(move |&j| cells[j] != WALL)
}

/// Breadth-first distances from `from` and the number of shortest paths to
/// each cell, capped at 2.
fn shortest(cells: &[u8], n: usize, from: usize) -> (Vec<usize>, Vec<u8>) {
    let (mut dist, mut count) = (vec![usize::MAX; cells.len()], vec![0u8; cells.len()]);
    (dist[from], count[from]) = (0, 1);
    let mut queue = VecDeque::from([from]);
    while let Some(i) = queue.pop_front() {
        for j in neighbours(cells, n, i) {
            if dist[j] == usize::MAX {
                (dist[j], count[j]) = (dist[i] + 1, count[i]);
                queue.push_back(j);
            } else if dist[j] == dist[i] + 1 {
                count[j] = (count[j] + count[i]).min(2);
            }
        }
    }
    (dist, count)
}

fn carve(rng: &mut Rng, n: usize, loops: f64) -> Vec<u8> {
    let mut cells = vec![WALL; n * n];
    let nodes: Vec<usize> = (1..n).step_by(2).flat_map(|r| (1..n).step_by(2).map(move |c| r * n + c)).collect();
    let start = nodes[rng.below(nodes.len() as u64) as usize];
    cells[start] = OPEN;
    let mut stack = vec![start];
    while let Some(&i) = stack.last() {
        let (r, c) = (i / n, i % n);
        let mut next: Vec<(usize, usize)> = [(r >= 3).then(|| (i - 2 * n, i - n)), (r + 2 < n).then(|| (i + 2 * n, i + n)), (c >= 3).then(|| (i - 2, i - 1)), (c + 2 < n).then(|| (i + 2, i + 1))]
            .into_iter()
            .flatten()
            .filter(|&(j, _)| cells[j] == WALL)
            .collect();
        if next.is_empty() {
            stack.pop();
            continue;
        }
        rng.shuffle(&mut next);
        let (j, wall) = next[0];
        (cells[j], cells[wall]) = (OPEN, OPEN);
        stack.push(j);
    }
    for (i, cell) in cells.iter_mut().enumerate() {
        let (r, c) = (i / n, i % n);
        let between = (r % 2 == 1 && c % 2 == 0 && c > 0 && c + 1 < n) || (r % 2 == 0 && c % 2 == 1 && r > 0 && r + 1 < n);
        if *cell == WALL && between && rng.f64() < loops {
            *cell = OPEN;
        }
    }
    cells
}

pub fn maze(rng: &mut Rng, c: MazeConfig) -> Maze {
    assert!(c.size >= 5, "a maze needs a side of at least 5");
    loop {
        let mut cells = carve(rng, c.size, c.loops);
        let open: Vec<usize> = (0..cells.len()).filter(|&i| cells[i] == OPEN).collect();
        for _ in 0..64 {
            let (s, g) = (open[rng.below(open.len() as u64) as usize], open[rng.below(open.len() as u64) as usize]);
            let (dist, count) = shortest(&cells, c.size, s);
            if dist[g] == usize::MAX || dist[g] < c.min_path || count[g] != 1 {
                continue;
            }
            let mut answer = cells.clone();
            let mut at = g;
            while dist[at] > 1 {
                at = neighbours(&cells, c.size, at).find(|&j| dist[j] + 1 == dist[at]).expect("a predecessor on the path");
                answer[at] = PATH;
            }
            (cells[s], cells[g], answer[s], answer[g]) = (START, GOAL, START, GOAL);
            let rows = |cells: &[u8]| cells.chunks(c.size).map(|r| String::from_utf8(r.to_vec()).expect("ASCII cells")).collect::<Vec<_>>().join("\n");
            return Maze { grid: rows(&cells), answer: rows(&answer), moves: dist[g] };
        }
    }
}
