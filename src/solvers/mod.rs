pub mod astar;

use crate::types::{Maze, Solution};
use crate::SolverType;
use rand::RngCore;

/// `rng`: `Some` randomizes the search order (`--nondeterministic`); `None` is deterministic.
pub fn solve_maze(solver: SolverType, maze: &Maze, rng: Option<&mut dyn RngCore>) -> Solution {
    match solver {
        SolverType::AStar => astar::solve(maze, rng),
    }
}