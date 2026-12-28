extern crate test;
use super::*;
use crate::test_util::*;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::sync::Arc;
use test::Bencher;

// パターン評価のテーブル（table-220710）。既定の評価関数ではなくなったので、無ければ None
// （これを使うテストとベンチは何もしない）。CI では両方をダウンロードする
fn load_linear_table() -> Option<PathBuf> {
    let path = workspace_path("table-220710");
    if path.join("config.yaml").exists() {
        Some(path)
    } else {
        eprintln!("table-220710 が無いので、パターン評価のテストを飛ばします");
        None
    }
}

fn load_stress_test_set() -> Vec<(Board, i8)> {
    let name = workspace_path("problem/stress_test_54_1k.b81r");
    let file = File::open(name).unwrap();
    let reader = BufReader::new(file);
    let mut dataset = Vec::new();
    for (_idx, line) in reader.lines().enumerate() {
        let line_str = line.unwrap();
        let desired: i8 = line_str[17..].parse().unwrap();
        match Board::from_base81(&line_str[..16]) {
            Ok(board) => {
                dataset.push((board, desired));
            }
            Err(_) => {
                panic!();
            }
        }
    }
    dataset
}

#[bench]
fn bench_eval(b: &mut Bencher) {
    let Some(path) = load_linear_table() else {
        return;
    };
    let evaluator = Arc::new(PatternLinearEvaluator::load(&path).unwrap());
    let dataset = load_stress_test_set();

    b.iter(|| {
        dataset
            .iter()
            .map(|(board, _)| evaluator.eval(*board) as i32)
            .sum::<i32>()
    });
}

// 重みの元データから、各パターンの8つの対称形を1マスずつ読んで評価値を計算する（参照実装）
fn reference_eval(folded: &FoldedEvaluator, board: Board) -> i16 {
    let start = *folded.config.stones_range.start();
    let end = *folded.config.stones_range.end();
    let stones = (BOARD_SIZE as i8 - popcnt(board.empty())).clamp(start, end);
    let table = &folded.weights[(stones - start) as usize];
    let mut score = table.constant_score;
    if stones % 2 == 1 {
        score += table.parity_score;
    }
    score += table.p_mobility_score * popcnt(board.mobility_bits()) as i16;
    score += table.o_mobility_score * popcnt(board.pass_unchecked().mobility_bits()) as i16;
    let mut pattern_score = 0i32;
    for pattern in table.pattern_tables.iter() {
        let cells: Vec<u64> = (0..BOARD_SIZE as u64)
            .filter(|&c| (pattern.mask >> c) & 1 == 1)
            .map(|c| 1u64 << c)
            .collect();
        for op in SquareGroup::all_elements() {
            let mut index = 0;
            let mut pow = 1;
            for &cell in cells.iter() {
                let square = op.apply(cell);
                if board.player & square != 0 {
                    index += pow;
                } else if board.opponent & square != 0 {
                    index += 2 * pow;
                }
                pow *= 3;
            }
            pattern_score += pattern.weights[index] as i32;
        }
    }
    smooth_val(score as i32 + pattern_score)
}

// 盤面の列: ストレステストの局面と、それらから決まった手順で打ち進めた局面（序盤から終盤まで）
fn eval_test_boards() -> Vec<Board> {
    let mut boards = Vec::new();
    for (start, _) in load_stress_test_set() {
        boards.push(start);
        boards.push(start.flip_diag());
    }
    let mut board = Board {
        player: 0x0000_0008_1000_0000,
        opponent: 0x0000_0010_0800_0000,
    };
    let mut seed = 0x1234_5678_9abc_def0u64;
    for _ in 0..200 {
        loop {
            boards.push(board);
            let moves = board.mobility_bits();
            if moves == 0 {
                match board.pass() {
                    Some(passed) if passed.mobility_bits() != 0 => {
                        board = passed;
                        continue;
                    }
                    _ => break,
                }
            }
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let n = seed % popcnt(moves) as u64;
            let pos = (1u64 << n).pdep(moves).trailing_zeros() as usize;
            board = board.play(pos).unwrap();
        }
        board = Board {
            player: 0x0000_0008_1000_0000,
            opponent: 0x0000_0010_0800_0000,
        };
    }
    boards
}

#[test]
fn test_eval_matches_reference() {
    let Some(path) = load_linear_table() else {
        return;
    };
    let folded = FoldedEvaluator::load(&path).unwrap();
    let evaluator = PatternLinearEvaluator::load(&path).unwrap();
    let boards = eval_test_boards();
    assert!(boards.len() > 10000);
    for board in boards {
        assert_eq!(
            evaluator.eval(board),
            reference_eval(&folded, board),
            "{:?}",
            board
        );
        assert_eq!(
            evaluator.eval_with_mobility(board, board.mobility_bits()),
            evaluator.eval(board)
        );
    }
}

// eval_children（親局面からの差分で計算）が、子局面を1つずつ評価した値と一致すること
#[test]
fn test_eval_children_matches_eval() {
    let Some(path) = load_linear_table() else {
        return;
    };
    let evaluator = PatternLinearEvaluator::load(&path).unwrap();
    let mut checked = 0;
    for board in eval_test_boards() {
        let children: Vec<(Board, u64)> = board
            .next_iter()
            .map(|(child, _)| (child, child.mobility_bits()))
            .collect();
        let mut scores = vec![0; children.len()];
        evaluator.eval_children(board, &children, &mut scores);
        for (&(child, _), &score) in children.iter().zip(scores.iter()) {
            assert_eq!(score, evaluator.eval(child), "{:?} -> {:?}", board, child);
            checked += 1;
        }
    }
    assert!(checked > 100000);
}

// パターンが少なく u16x16 1本に収まる評価関数（move ordering 用）でも、
// eval と eval_children が参照実装と一致すること。重みは乱数で作る
#[test]
fn test_small_pattern_set_matches_reference() {
    let config_path = workspace_path("configs/ordering-eval/config.yaml");
    let config = EvaluatorConfig::from_file(&config_path).unwrap();
    let (patterns, patterns_length, non_patterns_count) = config.pattern_info();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 2001) as i16 - 1000
    };
    let weights = config
        .stones_range
        .clone()
        .map(|_| {
            let packed: Vec<i16> = (0..(patterns_length + non_patterns_count))
                .map(|_| next())
                .collect();
            FoldedEvaluator::unpack_weights(&packed, &patterns, patterns_length)
        })
        .collect();
    let folded = FoldedEvaluator { config, weights };
    let evaluator = PatternLinearEvaluator::from_folded(&folded);
    assert!(matches!(evaluator.kind, PatternEvaluatorKind::One(_)));
    let mut checked = 0;
    for board in eval_test_boards() {
        assert_eq!(
            evaluator.eval(board),
            reference_eval(&folded, board),
            "{:?}",
            board
        );
        let children: Vec<(Board, u64)> = board
            .next_iter()
            .map(|(child, _)| (child, child.mobility_bits()))
            .collect();
        let mut scores = vec![0; children.len()];
        evaluator.eval_children(board, &children, &mut scores);
        for (&(child, _), &score) in children.iter().zip(scores.iter()) {
            assert_eq!(
                score,
                reference_eval(&folded, child),
                "{:?} -> {:?}",
                board,
                child
            );
            checked += 1;
        }
    }
    assert!(checked > 100000);
}
