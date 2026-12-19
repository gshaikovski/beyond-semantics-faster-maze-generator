use crate::types::{Maze, Solution, ReasoningEvent};
use rand::seq::SliceRandom;
use rand::{Rng, RngCore};

/// An open node
#[derive(Copy, Clone)]
struct AStarNode {
    x: u16,
    y: u16,
    g_score: u16,
    f_score: u16,
}

/// Source of random tie-breaks; `None` = deterministic.
type TieRng<'a> = Option<&'a mut dyn RngCore>;

/// Searchformer's node order (`AStarState.__lt__`): smaller f first. Ties on f:
///
/// - deterministic: smaller (y, x), the order of its position hash `x + 100000 * y`;
/// - random: a fresh coin flip for every comparison.
fn less(a: &AStarNode, b: &AStarNode, rng: &mut TieRng) -> bool {
    if a.f_score != b.f_score {
        return a.f_score < b.f_score;
    }
    match rng {
        Some(rng) => rng.gen(),
        None => (a.y, a.x) < (b.y, b.x),
    }
}

// Port of CPython's `heapq`, which Searchformer uses. With coin-flip comparisons the odds of each
// tied node depend on the heap layout and on which pairs get compared, so another heap would give
// another distribution of traces.

fn sift_down(heap: &mut [AStarNode], start: usize, mut pos: usize, rng: &mut TieRng) {
    let item = heap[pos];
    while pos > start {
        let parent = (pos - 1) / 2;
        if !less(&item, &heap[parent], rng) {
            break;
        }
        heap[pos] = heap[parent];
        pos = parent;
    }
    heap[pos] = item;
}

fn sift_up(heap: &mut [AStarNode], start: usize, rng: &mut TieRng) {
    let item = heap[start];
    let mut pos = start;
    let mut child = 2 * pos + 1;
    while child < heap.len() {
        if child + 1 < heap.len() && !less(&heap[child], &heap[child + 1], rng) {
            child += 1;
        }
        heap[pos] = heap[child];
        pos = child;
        child = 2 * pos + 1;
    }
    heap[pos] = item;
    sift_down(heap, start, pos, rng);
}

fn heap_push(heap: &mut Vec<AStarNode>, node: AStarNode, rng: &mut TieRng) {
    heap.push(node);
    let last = heap.len() - 1;
    sift_down(heap, 0, last, rng);
}

fn heap_pop(heap: &mut Vec<AStarNode>, rng: &mut TieRng) -> Option<AStarNode> {
    let last = heap.pop()?;
    if heap.is_empty() {
        return Some(last);
    }
    let top = std::mem::replace(&mut heap[0], last);
    sift_up(heap, 0, rng);
    Some(top)
}

/// Drop the open node at (x, y) and re-heapify: `list.remove` + `heapify`.
fn heap_remove(heap: &mut Vec<AStarNode>, x: u16, y: u16, rng: &mut TieRng) {
    heap.retain(|n| (n.x, n.y) != (x, y));
    for pos in (0..heap.len() / 2).rev() {
        sift_up(heap, pos, rng);
    }
}

/// Manhattan distance heuristic
#[inline(always)]
fn manhattan_distance(x1: u16, y1: u16, x2: u16, y2: u16) -> u16 {
    ((x1 as i32 - x2 as i32).abs() + (y1 as i32 - y2 as i32).abs()) as u16
}

/// A* pathfinding with reasoning trace.
///
/// Expands nodes and creates children in the same order as Searchformer's `astar.py` (Lehnert et
/// al. 2024), see `less`. The one difference: no leading `create` for the start cell.
///
/// - `rng = None`: deterministic; children in the order y+1, y-1, x-1, x+1.
/// - `rng = Some(_)`: non-deterministic; children in shuffled order.
pub fn solve(maze: &Maze, mut rng: Option<&mut dyn RngCore>) -> Solution {
    let mut reasoning: Vec<ReasoningEvent> = Vec::with_capacity(1000);
    let mut open_set: Vec<AStarNode> = Vec::with_capacity(256);
    
    // Use flat arrays for better cache locality
    let total_cells = maze.rows * maze.cols;
    let mut g_scores = vec![u16::MAX; total_cells];
    let mut came_from = vec![u32::MAX; total_cells];
    let mut closed_set = vec![false; total_cells];
    
    // Convert coordinates to u16 for efficiency
    let start_x = maze.start.0 as u16;
    let start_y = maze.start.1 as u16;
    let goal_x = maze.goal.0 as u16;
    let goal_y = maze.goal.1 as u16;
    let _cols = maze.cols as u16;
    
    // Initialize start node
    let start_idx = (start_y as usize) * maze.cols + (start_x as usize);
    let start_h = manhattan_distance(start_x, start_y, goal_x, goal_y);
    g_scores[start_idx] = 0;
    open_set.push(AStarNode {
        x: start_x,
        y: start_y,
        g_score: 0,
        f_score: start_h,
    });
    
    const DIRECTIONS: [(i16, i16); 4] = [(0, 1), (0, -1), (-1, 0), (1, 0)];
    
    while let Some(current_node) = heap_pop(&mut open_set, &mut rng) {
        let x = current_node.x;
        let y = current_node.y;
        let current_idx = (y as usize) * maze.cols + (x as usize);

        let g_score = current_node.g_score;
        let h_score = manhattan_distance(x, y, goal_x, goal_y);
        
        // Record close event
        reasoning.push(ReasoningEvent::Close { 
            x: x, 
            y: y, 
            g: g_score, 
            h: h_score 
        });
        
        // Found goal
        if x == goal_x && y == goal_y {
            break;
        }
        
        closed_set[current_idx] = true;
        
        // Explore neighbors
        let mut directions = DIRECTIONS;
        if let Some(rng) = rng.as_deref_mut() {
            directions.shuffle(rng);
        }
        for &(dx, dy) in &directions {
            let nx = x as i16 + dx;
            let ny = y as i16 + dy;
            
            // Check bounds
            if nx < 0 || nx >= maze.cols as i16 || ny < 0 || ny >= maze.rows as i16 {
                continue;
            }
            
            let nx = nx as u16;
            let ny = ny as u16;
            let neighbor_idx = (ny as usize) * maze.cols + (nx as usize);
            
            // Skip walls and closed nodes
            if !maze.get_cell(nx as usize, ny as usize) || closed_set[neighbor_idx] {
                continue;
            }
            
            let tentative_g = g_score + 1;
            
            // Update if this is a better path
            if tentative_g < g_scores[neighbor_idx] {
                // Already open through a longer route: replace that node
                if g_scores[neighbor_idx] != u16::MAX {
                    heap_remove(&mut open_set, nx, ny, &mut rng);
                }
                came_from[neighbor_idx] = current_idx as u32;
                g_scores[neighbor_idx] = tentative_g;
                
                let h = manhattan_distance(nx, ny, goal_x, goal_y);
                let f = tentative_g + h;
                
                // Record create event
                reasoning.push(ReasoningEvent::Create { 
                    x: nx, 
                    y: ny, 
                    g: tentative_g, 
                    h 
                });
                
                let node = AStarNode { x: nx, y: ny, g_score: tentative_g, f_score: f };
                heap_push(&mut open_set, node, &mut rng);
            }
        }
    }
    
    // Reconstruct path
    let mut path = Vec::with_capacity(100);
    let goal_idx = (goal_y as usize) * maze.cols + (goal_x as usize);
    let mut current_idx = goal_idx;
    
    // Check if goal was reached
    if came_from[goal_idx] != u32::MAX || current_idx == start_idx {
        while current_idx != start_idx {
            let x = (current_idx % maze.cols) as usize;
            let y = (current_idx / maze.cols) as usize;
            path.push((x, y));
            
            let prev_idx = came_from[current_idx];
            if prev_idx == u32::MAX {
                // No path found
                path.clear();
                break;
            }
            current_idx = prev_idx as usize;
        }
        
        if !path.is_empty() {
            path.push(maze.start);
            path.reverse();
        }
    }

    Solution { path, reasoning }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;
    use std::collections::{HashMap, HashSet, VecDeque};

    /// Build a maze from an ASCII map: `#` wall, `S` start, `G` goal, anything else floor.
    fn maze_from(map: &[&str]) -> Maze {
        let rows = map.len();
        let cols = map[0].len();
        let mut maze = Maze::new(rows, cols);
        for (y, line) in map.iter().enumerate() {
            assert_eq!(line.len(), cols, "ragged map");
            for (x, ch) in line.chars().enumerate() {
                maze.set_cell(x, y, ch != '#');
                match ch {
                    'S' => maze.start = (x, y),
                    'G' => maze.goal = (x, y),
                    _ => {}
                }
            }
        }
        maze
    }

    /// True shortest-path distances from `from`, by BFS: ground truth independent of A*.
    fn bfs(maze: &Maze, from: (usize, usize)) -> HashMap<(usize, usize), usize> {
        let mut dist = HashMap::from([(from, 0usize)]);
        let mut queue = VecDeque::from([from]);
        while let Some((x, y)) = queue.pop_front() {
            let d = dist[&(x, y)];
            for (dx, dy) in [(0i32, -1i32), (1, 0), (0, 1), (-1, 0)] {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx < 0 || ny < 0 || nx >= maze.cols as i32 || ny >= maze.rows as i32 {
                    continue;
                }
                let next = (nx as usize, ny as usize);
                if !maze.get_cell(next.0, next.1) || dist.contains_key(&next) {
                    continue;
                }
                dist.insert(next, d + 1);
                queue.push_back(next);
            }
        }
        dist
    }

    /// Check a solution against BFS ground truth.
    ///
    /// The properties that make the search sound on a graph with cycles, where a cell can be
    /// reached by several paths:
    /// - no cell is expanded (`close`d) twice — the closed set actually holds;
    /// - every `close` carries the cell's true distance from the start, so no cell is ever
    ///   settled on a worse path than one already found;
    /// - a `create` may come first by a longer route, then again at a strictly lower g (as in
    ///   Searchformer's A*), never below the true distance;
    /// - the emitted plan is a shortest path.
    ///
    /// Checked deterministically and under a handful of random tie-break seeds.
    fn assert_sound(maze: &Maze) {
        assert_sound_with(maze, None);
        for seed in 0..8 {
            assert_sound_with(maze, Some(&mut Xoshiro256PlusPlus::seed_from_u64(seed)));
        }
    }

    fn assert_sound_with(maze: &Maze, rng: Option<&mut dyn RngCore>) {
        let solution = solve(maze, rng);
        let dist = bfs(maze, maze.start);

        let mut closed: HashSet<(u16, u16)> = HashSet::new();
        let mut created: HashMap<(u16, u16), u16> = HashMap::new();
        for event in &solution.reasoning {
            let (kind, x, y, g, h) = match *event {
                ReasoningEvent::Close { x, y, g, h } => ("close", x, y, g, h),
                ReasoningEvent::Create { x, y, g, h } => ("create", x, y, g, h),
            };
            let cell = (x as usize, y as usize);
            assert!(maze.get_cell(cell.0, cell.1), "{kind} on a wall at {cell:?}");
            let true_g = dist[&cell];
            match kind {
                "create" => assert!(g as usize >= true_g, "create {cell:?} below g*"),
                _ => assert_eq!(g as usize, true_g, "{kind} {cell:?} carries g={g}, g*={true_g}"),
            }
            assert_eq!(
                h as usize,
                cell.0.abs_diff(maze.goal.0) + cell.1.abs_diff(maze.goal.1),
                "{kind} {cell:?} carries a wrong h"
            );
            match kind {
                "close" => assert!(closed.insert((x, y)), "{cell:?} closed twice"),
                _ => match created.insert((x, y), g) {
                    None => {}
                    Some(prev) => assert!(g < prev, "{cell:?} re-created at g={g} after g={prev}"),
                },
            }
        }

        match dist.get(&maze.goal) {
            None => assert!(solution.path.is_empty(), "path to an unreachable goal"),
            Some(&d) => {
                assert_eq!(solution.path.first(), Some(&maze.start));
                assert_eq!(solution.path.last(), Some(&maze.goal));
                assert_eq!(solution.path.len(), d + 1, "path is not a shortest path");
                for pair in solution.path.windows(2) {
                    let (a, b) = (pair[0], pair[1]);
                    assert_eq!(a.0.abs_diff(b.0) + a.1.abs_diff(b.1), 1, "path jumps");
                    assert!(maze.get_cell(b.0, b.1), "path crosses a wall");
                }
            }
        }
    }

    #[test]
    fn wall_free_grid_is_solved_optimally() {
        // Maximally looped: every interior cell has four ways in.
        assert_sound(&maze_from(&[
            "S.......", "........", "........", "........", "........", "........", "........",
            ".......G",
        ]));
    }

    #[test]
    fn two_paths_of_equal_length_round_a_loop() {
        // A single ring: the goal is reachable clockwise and anticlockwise at the same cost.
        assert_sound(&maze_from(&["S....", ".###.", ".###.", ".###.", "....G"]));
    }

    #[test]
    fn the_short_way_round_leads_away_from_the_goal() {
        // The Manhattan-favoured corridor to the right is a long detour; the shortest route
        // starts by moving away from the goal, so cells are reached from both sides.
        assert_sound(&maze_from(&[
            "..........",
            ".########.",
            ".#S#####G.",
            ".#.#####.#",
            ".#.......#",
            ".#########",
        ]));
    }

    #[test]
    fn goal_behind_a_sealed_wall_has_no_path() {
        let maze = maze_from(&["S..#..G", "...#...", "...#..."]);
        assert_sound(&maze);
        assert!(solve(&maze, None).path.is_empty());
    }

    /// The search events of `maze` solved non-deterministically from `seed`.
    fn events(maze: &Maze, seed: u64) -> Vec<ReasoningEvent> {
        solve(maze, Some(&mut Xoshiro256PlusPlus::seed_from_u64(seed))).reasoning
    }

    #[test]
    fn deterministic_search_matches_searchformer() {
        // Trace printed by Searchformer's `astar.py` for this map, minus its leading
        // `create 0 2 c0`. The ring makes (2, 2) open at g=4 first, then again at g=2.
        let maze = maze_from(&[".###.", "...#G", "S...."]);
        let trace: Vec<String> = solve(&maze, None)
            .reasoning
            .iter()
            .map(|e| match *e {
                ReasoningEvent::Close { x, y, g, .. } => format!("close {x} {y} c{g}"),
                ReasoningEvent::Create { x, y, g, .. } => format!("create {x} {y} c{g}"),
            })
            .collect();
        assert_eq!(
            trace.join(" "),
            "close 0 2 c0 create 0 1 c1 create 1 2 c1 close 0 1 c1 create 0 0 c2 create 1 1 c2 \
             close 1 1 c2 create 2 1 c3 close 2 1 c3 create 2 2 c4 close 1 2 c1 create 2 2 c2 \
             close 2 2 c2 create 3 2 c3 close 3 2 c3 create 4 2 c4 close 4 2 c4 create 4 1 c5 \
             close 4 1 c5"
        );
        assert_sound(&maze);
    }

    #[test]
    fn random_ties_have_searchformer_odds() {
        // Open 3x3: after two closes the frontier is one g=1 cell and two g=2 cells, all at f = 4.
        // Enumerating every coin flip of Searchformer's `astar.py` closes the g=1 cell third with
        // probability 1/4. A uniform pick would give 1/3, and preferring the smaller g would give 1.
        let maze = maze_from(&["S..", "...", "..G"]);
        let g1_third = (0..4000)
            .filter(|&seed| {
                let mut closes = events(&maze, seed).into_iter().filter_map(|e| match e {
                    ReasoningEvent::Close { g, .. } => Some(g),
                    _ => None,
                });
                closes.nth(2) == Some(1)
            })
            .count();
        // Binomial(4000, 1/4): [890, 1110] is +-4 sigma.
        assert!((890..=1110).contains(&g1_third), "{g1_third}/4000 closed the g=1 cell third");
    }

    #[test]
    fn nondeterministic_children_are_created_in_shuffled_order() {
        // S's two children: right (1, 0) comes first in the fixed order, so should lead half the time.
        let maze = maze_from(&["S....", ".###.", ".###.", ".###.", "....G"]);
        let right_first = (0..1000)
            .filter(|&seed| {
                let first_create = events(&maze, seed).into_iter().find_map(|e| match e {
                    ReasoningEvent::Create { x, y, .. } => Some((x, y)),
                    _ => None,
                });
                first_create == Some((1, 0))
            })
            .count();
        // A fair coin over 1000 seeds: [430, 570] is +-4.4 sigma.
        assert!((430..=570).contains(&right_first), "{right_first}/1000 created right first");
    }

    #[test]
    fn random_looped_mazes_agree_with_bfs() {
        // Random wall fields are riddled with cycles (unlike the spanning-tree generators), so
        // this is the case the closed set has to get right.
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(20260805);
        let (rows, cols) = (12, 12);
        let mut solvable = 0;
        let mut looped = 0;
        for _ in 0..500 {
            let mut maze = Maze::new(rows, cols);
            for y in 0..rows {
                for x in 0..cols {
                    maze.set_cell(x, y, rng.gen_bool(0.75));
                }
            }
            maze.start = (0, 0);
            maze.goal = (cols - 1, rows - 1);
            maze.set_cell(maze.start.0, maze.start.1, true);
            maze.set_cell(maze.goal.0, maze.goal.1, true);
            assert_sound(&maze);
            let dist = bfs(&maze, maze.start);
            solvable += dist.contains_key(&maze.goal) as usize;
            // Cycles exist iff the reachable component has more edges than a spanning tree.
            let edges: usize = dist
                .keys()
                .map(|&(x, y)| {
                    [(1i32, 0i32), (0, 1)]
                        .iter()
                        .filter(|(dx, dy)| {
                            dist.contains_key(&((x as i32 + dx) as usize, (y as i32 + dy) as usize))
                        })
                        .count()
                })
                .sum();
            looped += (edges + 1 > dist.len()) as usize;
        }
        // Guard the fixture itself: the sample has to actually contain solvable, looped mazes.
        assert!(solvable > 100, "only {solvable}/500 solvable");
        assert!(looped > 400, "only {looped}/500 had cycles");
    }
}