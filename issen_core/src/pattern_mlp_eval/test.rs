use super::*;
use rand::prelude::*;
use std::io::Write;

const SHIFTS: [i32; 3] = [7, 6, 5];

// 乱数で作ったネットワーク。ファイルに書いて PatternMlpEvaluator に読ませ、同じ重みを参照実装でも使う
struct RandomNet {
    front: usize,
    hidden: [usize; 2],
    buckets: usize,
    // 表の枚数と、1枚の行数
    stages: usize,
    stage_rows: usize,
    // 石数の偶奇を入力に持つか、パスの局面をパスしたあとで評価するか
    parity: bool,
    pass_flip: bool,
    row_width: usize,
    groups: Vec<usize>,
    screlu: bool,
    // 対称形ごとの（マスの並び、表の先頭の行）
    instances: Vec<(Vec<usize>, usize)>,
    rows: Vec<i8>,
    bias: Vec<i16>,
    // バケットごとの (w1, b1, w2, b2, w3, b3)
    layers: Vec<(Vec<i16>, Vec<i32>, Vec<i16>, Vec<i32>, Vec<i16>, i32)>,
}

impl RandomNet {
    fn new(
        rng: &mut SmallRng,
        front: usize,
        hidden: [usize; 2],
        buckets: usize,
        stages: usize,
        groups: Vec<usize>,
        screlu: bool,
        parity: bool,
        pass_flip: bool,
    ) -> Self {
        let row_width = (front + buckets).div_ceil(32) * 32;
        let mut instances = Vec::new();
        let mut row_count = 0;
        for _ in 0..groups.iter().sum::<usize>() {
            let len = rng.random_range(3..=7);
            let mut squares: Vec<usize> = (0..64).collect();
            squares.shuffle(rng);
            squares.truncate(len);
            instances.push((squares, row_count));
            row_count += 3usize.pow(len as u32);
        }
        let mut rows = vec![0i8; stages * row_count * row_width];
        for row in rows.chunks_exact_mut(row_width) {
            for v in row[..front].iter_mut() {
                *v = rng.random_range(-70..=70);
            }
            for v in row[front..front + buckets].iter_mut() {
                *v = rng.random_range(-127..=127);
            }
        }
        let bias = (0..front).map(|_| rng.random_range(-100..=300)).collect();
        let inputs = front + 3 + parity as usize;
        let layers = (0..buckets)
            .map(|_| {
                (
                    (0..hidden[0] * inputs)
                        .map(|_| rng.random_range(-40..=40))
                        .collect(),
                    (0..hidden[0])
                        .map(|_| rng.random_range(-20000..=30000))
                        .collect(),
                    (0..hidden[1] * hidden[0])
                        .map(|_| rng.random_range(-60..=60))
                        .collect(),
                    (0..hidden[1])
                        .map(|_| rng.random_range(-20000..=30000))
                        .collect(),
                    (0..hidden[1])
                        .map(|_| rng.random_range(-3000..=3000))
                        .collect(),
                    rng.random_range(-100000..=100000),
                )
            })
            .collect();
        RandomNet {
            front,
            hidden,
            buckets,
            stages,
            stage_rows: row_count,
            parity,
            pass_flip,
            row_width,
            groups,
            screlu,
            instances,
            rows,
            bias,
            layers,
        }
    }

    fn write(&self, dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let instances: Vec<_> = self
            .instances
            .iter()
            .map(|(cells, offset)| serde_json::json!({"cells": cells, "offset": offset}))
            .collect();
        let config = serde_json::json!({
            "format": 2,
            "front": self.front,
            "hidden": self.hidden,
            "buckets": self.buckets,
            "row_width": self.row_width,
            "weight_shifts": SHIFTS,
            "activation": if self.screlu { "screlu" } else { "crelu" },
            "rows": self.stage_rows,
            "stages": self.stages,
            "extras": 3 + self.parity as usize,
            "pass_flip": self.pass_flip,
            "groups": self.groups,
            "instances": instances,
        });
        std::fs::write(dir.join("pattern_mlp.json"), config.to_string()).unwrap();
        let mut file = File::create(dir.join("weights.bin")).unwrap();
        file.write_all(&self.rows.iter().map(|&v| v as u8).collect::<Vec<u8>>())
            .unwrap();
        let mut put16 = |values: &[i16]| {
            for v in values {
                file.write_all(&v.to_le_bytes()).unwrap();
            }
        };
        put16(&self.bias);
        drop(put16);
        for (w1, b1, w2, b2, w3, b3) in self.layers.iter() {
            let i16s = |values: &[i16]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
            let i32s = |values: &[i32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
            file.write_all(&i16s(w1)).unwrap();
            file.write_all(&i32s(b1)).unwrap();
            file.write_all(&i16s(w2)).unwrap();
            file.write_all(&i32s(b2)).unwrap();
            file.write_all(&i16s(w3)).unwrap();
            file.write_all(&i32s(&[*b3])).unwrap();
        }
    }

    // 1マスずつ読んで計算する参照実装
    fn reference_eval(&self, board: Board) -> i16 {
        if self.pass_flip && board.mobility_bits() == 0 && board.pass_unchecked().mobility_bits() != 0 {
            return -self.reference_eval(board.pass_unchecked());
        }
        let stones = popcnt(board.player | board.opponent) as i32;
        let bucket = (((stones - 12).max(0) as usize) * self.buckets / 49).min(self.buckets - 1);
        let stage = (((stones - 12).max(0) as usize) * self.stages / 49).min(self.stages - 1);
        let mut input = vec![0i32; self.front];
        let mut psqt = 0i32;
        let mut start = 0;
        for &count in self.groups.iter() {
            let mut acc = vec![0i32; self.front];
            for (cells, offset) in self.instances[start..start + count].iter() {
                let mut index = 0;
                for (k, &cell) in cells.iter().enumerate() {
                    let digit = if (board.player >> cell) & 1 == 1 {
                        1
                    } else if (board.opponent >> cell) & 1 == 1 {
                        2
                    } else {
                        0
                    };
                    index += digit * 3usize.pow(k as u32);
                }
                let row = &self.rows[(stage * self.stage_rows + offset + index) * self.row_width..][..self.row_width];
                for (a, &v) in acc.iter_mut().zip(row.iter()) {
                    *a += v as i32;
                }
                psqt += row[self.front + bucket] as i32;
            }
            for ((x, &a), &b) in input.iter_mut().zip(acc.iter()).zip(self.bias.iter()) {
                let c = (4 * a + b as i32).clamp(0, 256);
                *x += if self.screlu { (c * c) >> 8 } else { c };
            }
            start += count;
        }
        input.push((stones - 36) * 8);
        input.push(popcnt(board.mobility_bits()) as i32 * 16);
        input.push(popcnt(board.pass_unchecked().mobility_bits()) as i32 * 16);
        if self.parity {
            input.push((stones & 1) * 256);
        }
        let (w1, b1, w2, b2, w3, b3) = &self.layers[bucket];
        let dense = |weights: &[i16], bias: &[i32], x: &[i32], shift: i32| -> Vec<i32> {
            bias.iter()
                .enumerate()
                .map(|(o, &b)| {
                    let sum: i32 = x
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| v * weights[o * x.len() + i] as i32)
                        .sum();
                    ((sum + b + (1 << (shift - 1))) >> shift).clamp(0, 256)
                })
                .collect()
        };
        let h1 = dense(w1, b1, &input, SHIFTS[0]);
        let h2 = dense(w2, b2, &h1, SHIFTS[1]);
        let out: i32 = h2
            .iter()
            .zip(w3.iter())
            .map(|(&h, &w)| h * w as i32)
            .sum::<i32>()
            + b3
            + (1 << (SHIFTS[2] - 1));
        smooth_val((out >> SHIFTS[2]) + 16 * psqt)
    }
}

fn random_board(rng: &mut SmallRng) -> Board {
    let mut board = Board::initial_state();
    let plies = rng.random_range(0..56);
    for _ in 0..plies {
        let moves: Vec<Board> = board.next_iter().map(|(next, _)| next).collect();
        board = if moves.is_empty() {
            if board.is_gameover() {
                break;
            }
            board.pass_unchecked()
        } else {
            moves[rng.random_range(0..moves.len())]
        };
    }
    board
}

fn check(
    name: &str,
    front: usize,
    hidden: [usize; 2],
    buckets: usize,
    stages: usize,
    groups: Vec<usize>,
    screlu: bool,
    extended: bool,
) {
    let mut rng = SmallRng::seed_from_u64(20261221);
    let net = RandomNet::new(
        &mut rng, front, hidden, buckets, stages, groups, screlu, extended, extended,
    );
    let dir = std::env::temp_dir().join(format!(
        "issen-pattern-mlp-test-{}-{name}",
        std::process::id()
    ));
    net.write(&dir);
    let evaluator = PatternMlpEvaluator::load(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    for _ in 0..2000 {
        let board = random_board(&mut rng);
        let expected = net.reference_eval(board);
        assert_eq!(evaluator.eval(board), expected);
        assert_eq!(
            evaluator.eval_with_mobility(board, board.mobility_bits()),
            expected
        );
        let children: Vec<(Board, u64)> = board
            .next_iter()
            .map(|(next, _)| (next, next.mobility_bits()))
            .collect();
        let mut scores = vec![0i16; children.len()];
        evaluator.eval_children(board, &children, &mut scores);
        for (&(child, _), &score) in children.iter().zip(scores.iter()) {
            assert_eq!(score, net.reference_eval(child));
        }
    }
}

#[test]
fn test_single_accumulator() {
    check("acc", 24, [16, 16], 8, 1, vec![46], false, false);
}

#[test]
fn test_accumulator_per_view() {
    check("view", 24, [16, 16], 8, 1, vec![10; 8], false, false);
}

#[test]
fn test_wide() {
    check("wide", 56, [32, 24], 4, 1, vec![30, 20], true, false);
}

#[test]
fn test_screlu() {
    check("screlu", 24, [16, 16], 8, 1, vec![10; 8], true, false);
}

#[test]
fn test_stages() {
    check("stages", 24, [16, 16], 8, 3, vec![11; 8], true, false);
}

#[test]
fn test_parity_and_pass() {
    check("parity", 24, [16, 16], 8, 2, vec![11; 8], true, true);
}

// 学習した重み（対称変換ごとのアキュムレータ）は、盤面の対称変換8通りで同じ値を返す。
// 重みは git で管理していないので、無ければ何もしない
#[test]
fn test_symmetry() {
    let dir = crate::test_util::workspace_path(crate::setup::DEFAULT_MIDGAME_EVAL);
    let Some(evaluator) = PatternMlpEvaluator::load(Path::new(&dir)) else {
        return;
    };
    let mut rng = SmallRng::seed_from_u64(8);
    for _ in 0..2000 {
        let board = random_board(&mut rng);
        let expected = evaluator.eval(board);
        let mut b = board;
        for _ in 0..4 {
            b = b.rot90();
            assert_eq!(evaluator.eval(b), expected);
            assert_eq!(evaluator.eval(b.flip_diag()), expected);
        }
    }
}
