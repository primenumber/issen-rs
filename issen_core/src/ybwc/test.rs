use super::*;
use crate::test_util::*;
use std::fs::File;
use std::io::{BufRead, BufReader};

fn load_stress_test_set() -> Vec<(Board, i8)> {
    let name = workspace_path("problem/stress_test_54_1k.b81r");
    let reader = BufReader::new(File::open(name).unwrap());
    reader
        .lines()
        .map(|line| {
            let line = line.unwrap();
            (
                Board::from_base81(&line[..16]).unwrap(),
                line[17..].parse().unwrap(),
            )
        })
        .collect()
}

// 並列部分を空きマスの少ない局面まで広げて、分割・手伝い・打ち切りを通す
fn check_ybwc(num_threads: usize, window: Option<i8>) {
    let mut solve_obj = setup_for_test();
    solve_obj.params.parallel_empties_limit = 5;
    solve_obj.params.selective_parallel_empties_limit = 5;
    solve_obj.params.res_cache_limit = 5;
    let dataset = load_stress_test_set();
    for &(board, desired) in dataset.iter() {
        solve_obj.cache_generation += 1;
        match window {
            None => {
                let (res, best, _stat) = ybwc(
                    &mut solve_obj,
                    board,
                    (-(BOARD_SIZE as i8), BOARD_SIZE as i8),
                    false,
                    0,
                    Some(num_threads),
                );
                assert_eq!(res, desired);
                // 最善手を打った先の値が一致すること
                if let Some(Hand::Play(pos)) = best {
                    let next = board.play(pos).unwrap();
                    let (child, _stat) = solve_inner(
                        &mut solve_obj,
                        next,
                        (-(BOARD_SIZE as i8), BOARD_SIZE as i8),
                        false,
                    );
                    assert_eq!(-child, desired);
                }
            }
            Some(alpha) => {
                // null window でも fail-soft の結果が正しい側にあること
                let (res, _best, _stat) = ybwc(
                    &mut solve_obj,
                    board,
                    (alpha, alpha + 1),
                    false,
                    0,
                    Some(num_threads),
                );
                if desired > alpha {
                    assert!(res > alpha && res <= desired);
                } else {
                    assert!(res <= alpha && res >= desired);
                }
            }
        }
    }
}

#[test]
fn test_ybwc_single_thread() {
    check_ybwc(1, None);
}

#[test]
fn test_ybwc_parallel() {
    check_ybwc(8, None);
}

#[test]
fn test_ybwc_parallel_null_window() {
    check_ybwc(8, Some(0));
    check_ybwc(8, Some(-9));
}
