extern crate test;
use super::*;
use crate::endgame::*;
use crate::test_util::*;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use std::fs::File;
use std::io::{BufRead, BufReader};
use test::Bencher;

// 未試行のマス remain から、次に試すマスを選ぶ
fn pick(ordering: MoveOrdering, remain: u64, empties: u64) -> usize {
    let mut c = remain;
    if matches!(ordering, MoveOrdering::Parity | MoveOrdering::ParityCorner) {
        let mut odd = 0;
        for quadrant in [0x0000_0000_0F0F_0F0Fu64, 0x0000_0000_F0F0_F0F0, 0x0F0F_0F0F_0000_0000, 0xF0F0_F0F0_0000_0000] {
            if (empties & quadrant).count_ones() % 2 == 1 {
                odd |= quadrant;
            }
        }
        if c & odd != 0 {
            c &= odd;
        }
    }
    if matches!(ordering, MoveOrdering::Corner | MoveOrdering::ParityCorner) && c & 0x8100_0000_0000_0081 != 0 {
        c &= 0x8100_0000_0000_0081;
    }
    c.trailing_zeros() as usize
}

const ORDERINGS: [MoveOrdering; 4] = [
    MoveOrdering::Naive,
    MoveOrdering::Corner,
    MoveOrdering::Parity,
    MoveOrdering::ParityCorner,
];

// solve_small と同じノード数の数え方をする、表を使わない参照実装。Naive なら手順も solve_small と同じ
fn reference(
    ordering: MoveOrdering,
    board: Board,
    (mut alpha, beta): (i8, i8),
    passed: bool,
    count: &mut usize,
) -> i8 {
    let rem = board.empty().count_ones();
    if rem == 0 {
        return board.score();
    }
    if rem == 1 {
        let pos = board.empty().trailing_zeros() as usize;
        if let Some(next) = board.play(pos) {
            *count += 1;
            return -next.score();
        }
        if let Some(next) = board.pass_unchecked().play(pos) {
            *count += 2;
            return next.score();
        }
        return board.score();
    }
    *count += 1;
    let mut res = -64;
    let mut pass = true;
    let mut remain = board.empty();
    while remain != 0 {
        let pos = pick(ordering, remain, board.empty());
        remain &= !(1 << pos);
        let Some(next) = board.play(pos) else {
            continue;
        };
        pass = false;
        res = res.max(-reference(ordering, next, (-beta, -alpha), false, count));
        alpha = alpha.max(res);
        if alpha >= beta {
            return res;
        }
    }
    if pass {
        if passed {
            return board.score();
        }
        return -reference(ordering, board.pass_unchecked(), (-beta, -alpha), true, count);
    }
    res
}

fn load_stress_test_set() -> Vec<Board> {
    let file = File::open(workspace_path("problem/stress_test_54_1k.b81r")).unwrap();
    BufReader::new(file)
        .lines()
        .map(|line| Board::from_base81(&line.unwrap()[..16]).unwrap())
        .collect()
}

// 空きマス 10 の局面からランダムに打ち進めて、空きマス rem の局面を作る（途中で終局したものは除く）
fn make_positions(rem: u32, per_board: usize, rng: &mut SmallRng) -> Vec<Board> {
    let mut res = Vec::new();
    for &root in load_stress_test_set().iter() {
        for _ in 0..per_board {
            let mut board = root;
            while board.empty().count_ones() > rem {
                let nexts: Vec<_> = board.next_iter().map(|(next, _)| next).collect();
                if nexts.is_empty() {
                    if board.is_gameover() {
                        break;
                    }
                    board = board.pass_unchecked();
                } else {
                    board = nexts[rng.random_range(0..nexts.len())];
                }
            }
            if board.empty().count_ones() == rem {
                res.push(board);
            }
        }
    }
    res
}

fn random_window(rng: &mut SmallRng) -> (i8, i8) {
    match rng.random_range(0..3) {
        0 => (-64, 64),
        1 => {
            let alpha = rng.random_range(-20..20);
            (alpha, alpha + 1)
        }
        _ => {
            let alpha = rng.random_range(-64..64);
            (alpha, rng.random_range(alpha + 1..=64))
        }
    }
}

fn check(problems: &[(Board, (i8, i8))]) {
    for ordering in ORDERINGS {
        let mut expected_count = 0;
        let expected: Vec<_> = problems
            .iter()
            .map(|&(board, window)| reference(ordering, board, window, false, &mut expected_count))
            .collect();
        let mut results = vec![0; problems.len()];
        let count = solve_batch(problems, &mut results, ordering);
        assert_eq!(results, expected, "{:?}", ordering);
        assert_eq!(count, expected_count, "{:?}", ordering);
    }
}

#[test]
fn test_solve_batch() {
    let mut rng = SmallRng::seed_from_u64(0xDEADBEAF);
    for rem in 0..=8 {
        let problems: Vec<_> = make_positions(rem, 2, &mut rng)
            .into_iter()
            .map(|board| (board, random_window(&mut rng)))
            .collect();
        assert!(problems.len() > 1000);
        check(&problems);
    }
}

// 1 局面を 8 レーンに分けて探索する。fail-soft の値は手を探索する順序で変わるので、
// 窓の中なら真の値に一致し、窓の外なら同じ側に外れていることを確かめる
#[test]
fn test_lane_solver() {
    let mut rng = SmallRng::seed_from_u64(0xDEADBEAF);
    let mut solver = LaneSolver::new();
    // (min_split_empties, 順序, レーン数, lower_empties, speculate)。lower_empties 12 は二層にしない場合
    for (min_split_empties, ordering, lanes_used, lower_empties, speculate) in [
        (2, MoveOrdering::Naive, 8, 12, 0),
        (4, MoveOrdering::ParityCorner, 8, 12, 0),
        (3, MoveOrdering::Corner, 16, 12, 0),
        (4, MoveOrdering::ParityCorner, 8, 6, 1),
        (4, MoveOrdering::Naive, 8, 2, 2),
        (4, MoveOrdering::Corner, 8, 4, 0),
        (4, MoveOrdering::ParityCorner, 16, 5, 2),
        (4, MoveOrdering::ParityCorner, 8, 3, 1),
    ] {
        solver.speculate = speculate;
        solver.upper_lanes_used = lanes_used;
        solver.min_split_empties = min_split_empties;
        solver.lanes_used = lanes_used;
        solver.lower_empties = lower_empties;
        solver.set_ordering(ordering);
        for rem in 0..=10 {
            for board in make_positions(rem, 1, &mut rng) {
                let (alpha, beta) = random_window(&mut rng);
                let mut count = 0;
                let exact = reference(MoveOrdering::Naive, board, (-64, 64), false, &mut count);
                let (res, _count) = solver.solve(board, (alpha, beta));
                if exact <= alpha {
                    assert!(exact <= res && res <= alpha);
                } else if exact >= beta {
                    assert!(beta <= res && res <= exact);
                } else {
                    assert_eq!(res, exact, "{} {} {} {:?} {:?} {}", lower_empties, solver.speculate, rem, (alpha, beta), ordering, board.to_base81());
                }
            }
        }
    }
}

// 問題数がレーン数より少ないとき
#[test]
fn test_solve_batch_few() {
    let mut rng = SmallRng::seed_from_u64(0xDEADBEAF);
    let boards = make_positions(6, 1, &mut rng);
    for len in 0..20 {
        let problems: Vec<_> = boards[len..len * 2].iter().map(|&board| (board, (-64, 64))).collect();
        check(&problems);
    }
}

fn bench_problems(rem: u32) -> Vec<(Board, (i8, i8))> {
    let mut rng = SmallRng::seed_from_u64(0xDEADBEAF);
    make_positions(rem, 4, &mut rng)
        .into_iter()
        .map(|board| {
            let alpha = rng.random_range(-8..8);
            (board, (alpha, alpha + 1))
        })
        .collect()
}

fn bench_batch(b: &mut Bencher, rem: u32) {
    let problems = bench_problems(rem);
    let mut results = vec![0; problems.len()];
    b.iter(|| solve_batch(&problems, &mut results, MoveOrdering::ParityCorner));
}

fn bench_scalar(b: &mut Bencher, rem: u32) {
    let mut obj = setup_for_test();
    let problems = bench_problems(rem);
    b.iter(|| {
        let mut sum = 0;
        for &(board, window) in problems.iter() {
            let (_res, stat) = solve_inner(&mut obj, board, window, false);
            sum += stat.node_count;
        }
        sum
    });
}

#[bench]
fn bench_batch_4(b: &mut Bencher) {
    bench_batch(b, 4);
}

#[bench]
fn bench_scalar_4(b: &mut Bencher) {
    bench_scalar(b, 4);
}

#[bench]
fn bench_batch_6(b: &mut Bencher) {
    bench_batch(b, 6);
}

#[bench]
fn bench_scalar_6(b: &mut Bencher) {
    bench_scalar(b, 6);
}

#[bench]
fn bench_batch_8(b: &mut Bencher) {
    bench_batch(b, 8);
}

#[bench]
fn bench_scalar_8(b: &mut Bencher) {
    bench_scalar(b, 8);
}

fn best_time(repeat: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..repeat {
        let start = std::time::Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64());
    }
    best
}

// まとめ解きの速度とノード数を、手の順序ごとにスカラー版と比べる
// （cargo test --release -p issen_core print_batch -- --nocapture --ignored）
#[test]
#[ignore]
fn print_batch() {
    let mut obj = setup_for_test();
    for rem in [4, 5, 6, 7, 8, 10] {
        let problems = bench_problems(rem);
        let mut results = vec![0; problems.len()];
        for (ordering, lanes_used) in ORDERINGS.into_iter().flat_map(|o| [(o, 8), (o, 16)]) {
            let mut lanes = Lanes::new();
            let time = best_time(50, || {
                lanes = Lanes::new();
                lanes.ordering = ordering;
                solve_batch_impl(&mut lanes, &problems, &mut results, lanes_used, MAX_EMPTIES as u32);
            });
            println!(
                "rem {} {:?} x{}: {:.3} ms nodes {} ns/step {:.2} lane-steps/node {:.2} Mnps {:.1}",
                rem,
                ordering,
                lanes_used,
                time * 1e3,
                lanes.node_count,
                time * 1e9 / lanes.steps as f64,
                lanes.lane_steps as f64 / lanes.node_count as f64,
                lanes.node_count as f64 / time / 1e6,
            );
        }
        let mut nodes = 0;
        let time = best_time(50, || {
            nodes = 0;
            for &(board, window) in problems.iter() {
                nodes += solve_inner(&mut obj, board, window, false).1.node_count;
            }
        });
        println!("rem {} scalar: {:.3} ms nodes {} Mnps {:.1}", rem, time * 1e3, nodes, nodes as f64 / time / 1e6);
    }
}

// 1 局面を 8 レーンに分けたときの速度（cargo test --release -p issen_core print_lane_solver -- --nocapture --ignored）
#[test]
#[ignore]
fn print_lane_solver() {
    let mut obj = setup_for_test();
    for rem in [6, 8, 9, 10] {
        let problems = bench_problems(rem);
        // lower_empties 12 は二層にしない場合。(lower_empties, 二層で使うレーン数)
        for (ordering, (lower_empties, upper_lanes, speculate)) in [MoveOrdering::Naive, MoveOrdering::ParityCorner]
            .into_iter()
            .flat_map(|o| [(12, 8, 0), (6, 8, 0), (6, 8, 1), (6, 8, 2), (7, 8, 2), (5, 8, 2), (6, 16, 2)].map(|l| (o, l)))
        {
            if lower_empties != 12 && lower_empties >= rem {
                continue;
            }
            let lanes = if lower_empties == 12 { 8 } else { upper_lanes };
            let mut nodes = 0;
            let mut steps = (0, 0);
            let time = best_time(20, || {
                let mut solver = LaneSolver::new();
                solver.set_ordering(ordering);
                solver.lower_empties = lower_empties;
                solver.upper_lanes_used = upper_lanes;
                solver.speculate = speculate;
                nodes = 0;
                for &(board, window) in problems.iter() {
                    nodes += solver.solve(board, window).1;
                }
                steps = solver.steps();
            });
            println!(
                "rem {} {:?} lower {} x{}{}: {:.3} ms nodes {} utilization {:.1}% Mnps {:.1}",
                rem,
                ordering,
                lower_empties,
                lanes,
                ["", " spec1", " spec2"][speculate as usize],
                time * 1e3,
                nodes,
                100.0 * steps.1 as f64 / (steps.0 * lanes) as f64,
                nodes as f64 / time / 1e6,
            );
        }
        let mut nodes = 0;
        let time = best_time(20, || {
            nodes = 0;
            for &(board, window) in problems.iter() {
                nodes += solve_inner(&mut obj, board, window, false).1.node_count;
            }
        });
        println!("rem {} scalar: {:.3} ms nodes {} Mnps {:.1}", rem, time * 1e3, nodes, nodes as f64 / time / 1e6);
    }
}

// 使うレーン数を変えても、同じ結果とノード数になること
#[test]
fn test_solve_batch_lanes_used() {
    let mut rng = SmallRng::seed_from_u64(0xBEEF);
    let positions = make_positions(7, 1, &mut rng);
    let problems: Vec<_> = positions
        .into_iter()
        .take(2000)
        .map(|board| (board, random_window(&mut rng)))
        .collect();
    for ordering in ORDERINGS {
        let mut expected = vec![0; problems.len()];
        let expected_count = solve_batch(&problems, &mut expected, ordering);
        let mut lanes = Lanes::new();
        lanes.ordering = ordering;
        let mut results = vec![0; problems.len()];
        solve_batch_impl(&mut lanes, &problems, &mut results, 8, MAX_EMPTIES as u32);
        assert_eq!(results, expected, "{:?}", ordering);
        assert_eq!(lanes.node_count, expected_count, "{:?}", ordering);
    }
}

// solve_batch_two_level の参照実装。上位ノードは fastest-first、下位は reference
fn reference_two_level(
    ordering: MoveOrdering,
    lower_empties: u32,
    board: Board,
    (mut alpha, beta): (i8, i8),
    passed: bool,
    count: &mut usize,
) -> i8 {
    if board.empty().count_ones() <= lower_empties {
        return reference(ordering, board, (alpha, beta), false, count);
    }
    *count += 1;
    let mut nexts: Vec<(i8, Board)> = board
        .next_iter_with_mobility(board.mobility_bits())
        .map(|(next, _)| (weighted_mobility_from_bits(next.mobility_bits()), next))
        .collect();
    nexts.sort_by_key(|&(weighted, _)| weighted);
    if nexts.is_empty() {
        if passed {
            return board.score();
        }
        return -reference_two_level(ordering, lower_empties, board.pass_unchecked(), (-beta, -alpha), true, count);
    }
    let mut res = -64;
    for (_, next) in nexts {
        res = res.max(-reference_two_level(ordering, lower_empties, next, (-beta, -alpha), false, count));
        alpha = alpha.max(res);
        if alpha >= beta {
            break;
        }
    }
    res
}

#[test]
fn test_solve_batch_two_level() {
    let mut rng = SmallRng::seed_from_u64(0xF00D);
    for (rem, lower_empties) in [(7, 5), (8, 6), (9, 2), (10, 7), (10, 4), (5, 6)] {
        let problems: Vec<_> = make_positions(rem, 1, &mut rng)
            .into_iter()
            .take(300)
            .map(|board| (board, random_window(&mut rng)))
            .collect();
        for ordering in [MoveOrdering::Naive, MoveOrdering::ParityCorner] {
            let mut expected_count = 0;
            let expected: Vec<_> = problems
                .iter()
                .map(|&(board, window)| {
                    reference_two_level(ordering, lower_empties, board, window, false, &mut expected_count)
                })
                .collect();
            let mut results = vec![0; problems.len()];
            let count = solve_batch_two_level(&problems, &mut results, ordering, lower_empties);
            assert_eq!(results, expected, "{} {} {:?}", rem, lower_empties, ordering);
            assert_eq!(count, expected_count, "{} {} {:?}", rem, lower_empties, ordering);
        }
    }
}

// 二層のまとめ解きの速度とノード数を、レーンに流す空きマス数の上限ごとに比べる
// （cargo test --release -p issen_core print_two_level -- --nocapture --ignored）
#[test]
#[ignore]
fn print_two_level() {
    let mut obj = setup_for_test();
    for rem in [7, 8, 9, 10] {
        let problems = bench_problems(rem);
        let mut results = vec![0; problems.len()];
        for ordering in [MoveOrdering::Naive, MoveOrdering::Corner, MoveOrdering::ParityCorner] {
            for lower_empties in [12, 8, 7, 6, 5, 4] {
                if lower_empties != 12 && lower_empties >= rem {
                    continue;
                }
                let mut nodes = 0;
                let time = best_time(20, || {
                    nodes = solve_batch_two_level(&problems, &mut results, ordering, lower_empties);
                });
                println!(
                    "rem {} {:?} lower {}: {:.3} ms nodes {} Mnps {:.1}",
                    rem,
                    ordering,
                    lower_empties,
                    time * 1e3,
                    nodes,
                    nodes as f64 / time / 1e6
                );
            }
        }
        let mut nodes = 0;
        let time = best_time(20, || {
            obj.cache_generation += 1;
            nodes = 0;
            for &(board, window) in problems.iter() {
                nodes += solve_inner(&mut obj, board, window, false).1.node_count;
            }
        });
        println!("rem {} scalar: {:.3} ms nodes {} Mnps {:.1}", rem, time * 1e3, nodes, nodes as f64 / time / 1e6);
    }
}
